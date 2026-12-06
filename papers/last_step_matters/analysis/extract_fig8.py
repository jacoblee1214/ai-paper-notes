"""그림 8(15개 모델x벤치마크 패널, 쪽 17)의 곡선을 PDF 벡터에서 읽어 JSON으로 저장.
행 y축 보정은 눈금 글자(0.5, 0.9)의 중심 y로 한다. 패널 순서는 그림 순서(행: 모델, 열: BC, BC-zh, HLE)."""
import pymupdf, re, json, sys
from importlib.machinery import SourceFileLoader
here = __file__.rsplit('/', 1)[0]
ec = SourceFileLoader('ec', here + '/extract_curves.py').load_module()
pdf = sys.argv[1]
page = pymupdf.open(pdf)[16]
ticks = sorted([((w[1] + w[3]) / 2, float(w[4])) for w in page.get_text('words') if re.fullmatch(r'0\.[0-9]', w[4]) and w[0] < 130])
rows = [ticks[i:i + 5] for i in range(0, 25, 5)]  # 위에서 아래로 5행
series = ec.series(page)
colors = ['green', 'blue', 'orange', 'red', 'purple']
models = ['Qwen3.5-27B', 'Qwen3.5-122B-A10B', 'GLM-4.7', 'DeepSeek-V3.2', 'Kimi K2.6']
bms = ['BC', 'BC-zh', 'HLE']
res = {}
for color, pts in series:
    x0 = pts[0][0]; ymean = sum(y for _, y in pts) / len(pts)
    # 행: 눈금 범위로 판정
    r = min(range(5), key=lambda i: abs(ymean - (rows[i][0][0] + rows[i][-1][0]) / 2))
    c = 0 if x0 < 170 else (1 if x0 < 320 else 2)
    (ya, va), (yb, vb) = rows[r][0], rows[r][-1]  # 위쪽 눈금(0.9)와 아래쪽(0.5)
    vals = [round(vb + (y - yb) * (va - vb) / (ya - yb), 3) for _, y in pts]
    key = f'{models[r]}|{bms[c]}'
    res.setdefault(key, []).append({'color': color, 'values': vals})
json.dump(res, open(sys.argv[2], 'w'), indent=1)
print({k: len(v) for k, v in res.items()})
