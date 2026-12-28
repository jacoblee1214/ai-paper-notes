"""논문 그림 10(Elo 막대)의 막대 윗변을 픽셀로 읽는다. 입력: pdftoppm 300dpi로 자른 PNG 두 장(.scratch/f10-12.png).
눈금 위치는 그림에서 직접 확인한 픽셀 행(y)을 상수로 쓴다."""
import json, sys
import numpy as np
from PIL import Image
im = np.array(Image.open(sys.argv[1]).convert("RGB")).astype(int)
def is_bar(p):  # 파랑(149,181,224) 또는 옅은 청록(205,230,228)
    r,g,b=p
    return (abs(r-149)<14 and abs(g-181)<14 and abs(b-224)<14) or (abs(r-205)<10 and abs(g-231)<8 and abs(b-228)<8)
def tops(x_lo,x_hi,y_lo,y_hi):
    cols=[];prev=False;res=[]
    for x in range(x_lo,x_hi):
        col=[y for y in range(y_lo,y_hi) if is_bar(im[y,x])]
        has=len(col)>30
        if has: cols.append((x,min(col),max(col)))
        if (not has) and prev:
            xs=[c for c in cols]; res.append((xs[0][0],xs[-1][0],int(np.median([c[1] for c in xs])),int(np.median([c[2] for c in xs])))); cols=[]
        prev=has
    if cols: res.append((cols[0][0],cols[-1][0],int(np.median([c[1] for c in cols])),int(np.median([c[2] for c in cols]))))
    return res
# 축 눈금: (a) 1200 -> y=565, 1800 -> y=44 (눈금 글자 중심), (b) 1300 -> 565, 1700 -> 35
def elo(y,y0,v0,y1,v1): return v0+(y0-y)*(v1-v0)/(y0-y1)
a=[ (b[0],b[1],round(elo(b[2],565,1200,44,1800),1)) for b in tops(150,820,46,570)]
b=[ (c[0],c[1],round(elo(c[2],565,1300,35,1700),1)) for c in tops(1060,1730,100,570)]
print(json.dumps({"a":a,"b":b}))
