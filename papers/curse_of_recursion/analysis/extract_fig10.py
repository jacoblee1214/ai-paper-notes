"""arXiv v3 PDF의 그림 10(OPT-125m 세대별 퍼플렉시티)에서 실행 5개의 평균·오차막대를 벡터로 읽는다.
사용: python3 -I extract_fig10.py <paper.pdf> <out.json>
읽는 법: 축 눈금(검은 짧은 선)과 눈금 라벨로 y를 보정하고, 색마다 (a) 선 꼭짓점 10개 = 평균,
(b) 20꼭짓점 다각형 = 평균 ± SD 띠(위 10 + 아래 10)를 읽는다. 그림 해상도 한계로 값은 ±0.05 정도 오차가 있다.
"""
import sys, json, re
import numpy as np
import pymupdf

def main(pdf, out):
    doc = pymupdf.open(pdf)
    page = doc[10]  # 그림 10이 있는 쪽 (0부터 셈)
    dr = page.get_drawings()
    words = page.get_text('words')
    # 축 프레임 두 개 (검은 세로선 4개: x=108,295,340,527)
    frames = {'a': (108.06, 294.91), 'b': (339.87, 526.73)}
    y0f, y1f = 100.71, 223.40
    # y 눈금: 프레임 왼쪽 가까이 작은 검은 채움 도형
    ticks = []
    for d in dr:
        if d['type'] == 'fs' and d.get('fill') == (0.0, 0.0, 0.0):
            r = d['rect']
            if r.height < .01 or r.width < 3: ticks.append(r)
    res = {}
    for name, (xa, xb) in frames.items():
        yt = sorted(set(round(r.y0, 2) for r in ticks if abs(r.x1 - xa) < 4 and y0f - 1 <= r.y0 <= y1f + 1))
        labs = []
        for w in words:
            t = w[4]
            if re.fullmatch(r'\d+', t) and w[2] <= xa + 1 and xa - w[2] < 25 and y0f <= (w[1] + w[3]) / 2 <= y1f + 5:
                labs.append((float(t), (w[1] + w[3]) / 2))
        # 각 라벨을 가장 가까운 눈금에 연결
        pts = []
        for v, cy in labs:
            if not yt: continue
            p = min(yt, key=lambda t: abs(t - cy))
            if abs(p - cy) < 8: pts.append((p, v))
        pts = sorted(set(pts))
        A = np.polyfit([p for p, _ in pts], [v for _, v in pts], 1)
        resid = max(abs(np.polyval(A, [p for p, _ in pts]) - np.array([v for _, v in pts])))
        runs = []
        colors = {}
        for d in dr:
            if d['type'] == 's' and len(d['items']) == 9 and d.get('color') and xa <= d['rect'].x0 <= xa + 12:
                col = tuple(round(c, 3) for c in d['color'])
                ys = [d['items'][0][1].y] + [it[2].y for it in d['items']]
                colors[col] = {'mean': [float(np.polyval(A, y)) for y in ys]}
        for d in dr:
            if d['type'] == 'fs' and len(d['items']) == 20 and d.get('color') and xa <= d['rect'].x0 <= xa + 12:
                col = tuple(round(c, 3) for c in d['color'])
                pt = [d['items'][0][1]] + [it[2] for it in d['items']]
                # 20개 선분 = 위 가장자리 10점, 아래 가장자리 10점 (왼쪽 끝에서 오른쪽, 돌아옴)
                allp = [(p.x, p.y) for p in pt]
                top = sorted(set((round(x, 1), round(y, 3)) for x, y in allp))
                byx = {}
                for x, y in allp: byx.setdefault(round(x, 1), []).append(y)
                xs = sorted(byx)
                lo = [float(np.polyval(A, max(byx[x]))) for x in xs]   # 화면 y가 클수록 값이 작음
                hi = [float(np.polyval(A, min(byx[x]))) for x in xs]
                colors[col]['lo'] = lo; colors[col]['hi'] = hi
        res[name] = {'calib_resid': float(resid), 'ticks': pts, 'runs': list(colors.values())}
    json.dump(res, open(out, 'w'), indent=1)
    for k, v in res.items():
        print(k, 'calib resid', round(v['calib_resid'], 4), 'n runs', len(v['runs']))
        for r in v['runs']:
            print('  mean', [round(m, 2) for m in r['mean']])
            print('  sd  ', [round((h - l) / 2, 2) for h, l in zip(r['hi'], r['lo'])])

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
