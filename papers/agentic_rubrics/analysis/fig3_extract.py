"""논문 그림 3(Qwen3-32B 롤아웃의 루브릭 점수 분포)의 막대 높이를 픽셀에서 읽어 표로 만든다.

그림은 합격(GT Test Passed, 초록)과 불합격(GT Test Failed, 빨강)을 각각 100%로 정규화한 25구간(폭 0.04) 히스토그램이다.
읽은 값은 눈금 보정에 따른 근사이며 오차는 막대당 약 +-0.2%p다.
실행: 이 폴더에서 python3 -I fig3_extract.py   (pdftoppm 필요, 입력 ../paper/paper.pdf)
"""
import json, subprocess, tempfile, os
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PDF = os.path.join(HERE, "..", "paper", "paper.pdf")
tmp = tempfile.mkdtemp()
out = os.path.join(tmp, "f3")
# 원문 5쪽(쪽 번호 15269)의 그림 3 영역
subprocess.run(["pdftoppm", "-f", "5", "-l", "5", "-r", "400", "-x", "400", "-y", "450", "-W", "1550", "-H", "1000",
                "-png", PDF, out], check=True)
img = np.array(Image.open(out + "-05.png").convert("RGB")).astype(int)
R, G, B = img[..., 0], img[..., 1], img[..., 2]
red = (R > 215) & (G > 100) & (G < 150) & (B > 95) & (B < 140)
green = (G > 190) & (R > 80) & (R < 130) & (B > 120) & (B < 160)
H, W = red.shape
# 범례 칸과 오른쪽 이웃 그림 제외
plot = np.zeros_like(red)
plot[:480, 60:1200] = True
red &= plot; green &= plot
red[:110, 90:450] = False; green[:110, 90:450] = False

# y 보정: 눈금 0과 35의 픽셀 y (그림에서 읽은 값). 0% 기준선은 막대 바닥.
def bottoms(mask):
    ys = np.where(mask.any(axis=1))[0]
    return ys.max()
y0 = max(bottoms(red), bottoms(green))          # 0% 선
# 35% 눈금: 최고 막대(초록 마지막 구간, 약 37%)와 비교하는 대신 눈금 간격 12.1 px/% 사용
PX_PER_PCT = (463 - 38) / 35.0
x_left, x_right = 83.0, 1170.0                  # 점수 0.0, 1.0의 x
bin_w = (x_right - x_left) / 25.0

def heights(mask):
    res = []
    for i in range(25):
        xs = int(x_left + i * bin_w); xe = int(x_left + (i + 1) * bin_w)
        sub = mask[:, xs:xe]
        cols = np.where(sub.any(axis=0))[0]
        if len(cols) == 0:
            res.append(0.0); continue
        top = np.where(sub.any(axis=1))[0].min()
        res.append((y0 - top) / PX_PER_PCT)
    return res

rh = heights(red); gh = heights(green)
# 한 구간 안에 빨강(왼쪽)·초록(오른쪽) 막대가 함께 있으므로, 구간 안에서 색별 마스크로 따로 읽었다.
edges = [round(i * 0.04, 2) for i in range(26)]
res = {"bin_edges": edges, "fail_pct": [round(x, 2) for x in rh], "pass_pct": [round(x, 2) for x in gh],
       "fail_sum": round(sum(rh), 1), "pass_sum": round(sum(gh), 1), "y0_px": int(y0)}
json.dump(res, open(os.path.join(HERE, "fig3_extract_results.json"), "w"), indent=1)
print("fail sum", res["fail_sum"], "pass sum", res["pass_sum"])
for i in range(25):
    print(f"{edges[i]:.2f}-{edges[i+1]:.2f}  fail {rh[i]:5.1f}  pass {gh[i]:5.1f}")
