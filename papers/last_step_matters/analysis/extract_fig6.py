"""그림 6(확신 임계 τ에서 칸별 정밀도·재현율, 쪽 8)의 마커를 PDF 벡터에서 읽는다.
모델은 색, 벤치마크는 모양(원 BC, 사각 BC-zh, 삼각 HLE). 눈금 글자 중심으로 좌표를 보정한다. 범례 마커는 정밀도 0.3 미만으로 걸러 낸다."""
import json, re, sys, pymupdf
pdf, outp = sys.argv[1], sys.argv[2]
page = pymupdf.open(pdf)[7]
words = [(w[0], w[1], w[2], w[3], w[4]) for w in page.get_text('words') if w[0] > 300 and w[1] < 250 and re.fullmatch(r'[01]\.?\d?', w[4])]
cx = lambda w: (w[0] + w[2]) / 2
cy = lambda w: (w[1] + w[3]) / 2
xt = [w for w in words if w[1] > 200]                                        # x 눈금(아래 행 밑)
yt = [w for w in words if abs(w[0] - 330) < 3]                                 # y 눈금(왼쪽 열 왼쪽)
def fit(pairs):  # 두 점 직선: [(pos, val)]
    (p0, v0), (p1, v1) = pairs[0], pairs[-1]
    return lambda p: v0 + (p - p0) * (v1 - v0) / (p1 - p0)
colx = {0: fit(sorted([(cx(w), float(w[4])) for w in xt if cx(w) < 425])), 1: fit(sorted([(cx(w), float(w[4])) for w in xt if cx(w) >= 425]))}
rowy = {0: fit(sorted([(cy(w), float(w[4])) for w in yt if cy(w) < 140])), 1: fit(sorted([(cy(w), float(w[4])) for w in yt if cy(w) >= 140]))}
models = {(0.122, 0.467, 0.706): 'Qwen3.5-27B', (1.0, 0.498, 0.055): 'Qwen3.5-122B-A10B', (0.173, 0.627, 0.173): 'GLM-4.7',
          (0.839, 0.153, 0.157): 'DeepSeek-V3.2', (0.58, 0.404, 0.741): 'Kimi K2.6'}
res = []
for d in page.get_drawings():
    f = d.get('fill')
    if f is None: continue
    key = tuple(round(x, 3) for x in f)
    key = next((m for m in models if all(abs(a - b) < 0.01 for a, b in zip(m, key))), None)
    r = d['rect']
    if key is None or not (1 < r.width < 6 and 1 < r.height < 6): continue
    x, y = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
    if not (320 < x < 520 and 70 < y < 205): continue
    col = 0 if x < 422 else 1
    row = 0 if y < 140 else 1
    n = len(d['items']); shape = 'circle' if d['items'][0][0] == 'c' else ('square' if d['items'][0][0] == 're' else 'triangle')
    res.append({'model': models[key], 'shape': shape, 'tau': [0.8, 0.9][row], 'progress': [50, 100][col],
                'precision': round(colx[col](x), 3), 'recall': round(rowy[row](y), 3)})
res = [r for r in res if r['precision'] > 0.3]
json.dump(res, open(outp, 'w'), indent=1)
print(len(res))
