"""논문 그림 8(누적 막대)을 렌더한 PNG에서 구간 경계를 픽셀로 읽는다. 입력: .scratch/f8full-10.png (pdftoppm 300dpi)."""
import json, sys
import numpy as np
from PIL import Image

im = np.array(Image.open(sys.argv[1]).convert("RGB")).astype(int)
H, W, _ = im.shape
# 색 구분: SAM3D 하늘색-파랑(약 140,184,226), HY3D 옅은 청록(200,230,230), Trellis 청록(70,190,175), MIDI 옅은 회색(235,240,244)
def cls(p):
    r, g, b = p
    if abs(r-140) < 14 and abs(g-184) < 14 and abs(b-226) < 14: return "S"
    if abs(r-198) < 12 and abs(g-231) < 10 and abs(b-229) < 10: return "H"
    if abs(r-69) < 20 and abs(g-190) < 18 and abs(b-174) < 22: return "T"
    if abs(r-235) < 8 and abs(g-240) < 8 and abs(b-244) < 8: return "M"
    return "."

def scan(y, x_lo, x_hi):
    line = [cls(im[y, x]) for x in range(x_lo, x_hi)]
    segs = []; x = 0
    while x < len(line):
        if line[x] != ".":
            c = line[x]; x0 = x
            while x < len(line) and line[x] == c: x += 1
            segs.append((c, x0 + x_lo, x + x_lo))
        else: x += 1
    return [s_ for s_ in segs if s_[2]-s_[1] > 3]

def bars(x_lo, x_hi):
    ys = [y for y in range(H) if sum(1 for x in range(x_lo, x_hi) if cls(im[y, x]) == "S") > 150]
    groups = []
    for y in ys:
        if groups and y - groups[-1][-1] <= 1: groups[-1].append(y)
        else: groups.append([y])
    return [(g[len(g)//2], scan(g[len(g)//2], x_lo, x_hi)) for g in groups if len(g) > 20]

res = {"left": bars(0, 900), "right": bars(900, W)}
print(json.dumps(res))
