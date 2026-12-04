"""arXiv v3 PDF의 그림 11(세대별 생성 데이터의 문장 퍼플렉시티 히스토그램, 처음 실데이터로 학습한 모델이 평가)에서
막대를 벡터로 읽는다. x축은 log10(퍼플렉시티), y축은 Probability. 색은 세대(0,1,2,3,5,9).
사용: python3 -I extract_fig11.py <paper.pdf> <out.json>
"""
import sys, json, re
import numpy as np
import pymupdf

GEN_COLORS = {  # 범례 색 -> 세대
    (0.122, 0.467, 0.706): 0, (1.0, 0.498, 0.055): 1, (0.173, 0.627, 0.173): 2,
    (0.839, 0.153, 0.157): 3, (0.58, 0.404, 0.741): 5, (0.549, 0.337, 0.294): 9}

def near(c, ref, tol=0.01): return all(abs(a - b) < tol for a, b in zip(c, ref))

def main(pdf, out):
    doc = pymupdf.open(pdf); page = doc[11]
    words = page.get_text('words'); dr = page.get_drawings()
    # 축 프레임 (검은 세로선)
    xs = sorted(set(round(d['rect'].x0, 1) for d in dr if d['type'] == 's' and d.get('color') == (0.0, 0.0, 0.0) and d['rect'].width < .01 and d['rect'].height > 40))
    ymin = min(d['rect'].y0 for d in dr if d['type'] == 's' and d.get('color') == (0.0, 0.0, 0.0) and d['rect'].width < .01 and d['rect'].height > 40)
    ymax = max(d['rect'].y1 for d in dr if d['type'] == 's' and d.get('color') == (0.0, 0.0, 0.0) and d['rect'].width < .01 and d['rect'].height > 40)
    frames = [(xs[0], xs[1]), (xs[2], xs[3])]
    ticks = [d['rect'] for d in dr if d['type'] == 'fs' and d.get('fill') == (0.0, 0.0, 0.0)]
    res = {}
    for name, (xa, xb) in zip('ab', frames):
        # x: 10^0, 10^1, 10^2 눈금 (아래쪽 눈금 3개), y: 0.0..
        xt = sorted(r.x0 for r in ticks if abs(r.y0 - ymax) < 3 and xa - .5 <= r.x0 <= xb + .5 and r.width < .01)
        xl = []
        for w in words:
            if re.fullmatch(r'10[012]', w[4]) and xa - 5 <= (w[0] + w[2]) / 2 <= xb + 5 and w[1] > ymax - 2 and w[1] < ymax + 15:
                xl.append(((w[0] + w[2]) / 2, int(w[4][2:])))
        # 눈금 가까운 라벨 연결
        xp = []
        for cx, e in sorted(xl):
            t = min(xt, key=lambda t: abs(t - cx)); xp.append((t, float(e)))
        ax = np.polyfit([p for p, _ in xp], [v for _, v in xp], 1)
        yt = sorted(r.y0 for r in ticks if abs(r.x1 - xa) < 4 and r.height < .01)
        yl = [(((w[1] + w[3]) / 2), float(w[4])) for w in words if re.fullmatch(r'0\.\d', w[4]) and w[2] <= xa + 1 and xa - w[2] < 25 and ymin <= (w[1] + w[3]) / 2 <= ymax + 5]
        yp = []
        for cy, v in yl:
            t = min(yt, key=lambda t: abs(t - cy)); yp.append((t, v))
        ay = np.polyfit([p for p, _ in yp], [v for _, v in yp], 1)
        gens = {}
        for d in dr:
            if d['type'] != 'f' or not d.get('fill') or len(d['items']) != 1 or d['items'][0][0] != 're': continue
            r = d['rect']
            if not (xa <= r.x0 and r.x1 <= xb + .5 and ymin - .5 <= r.y0 and r.y1 <= ymax + .5): continue
            if abs(r.y1 - ymax) > 1.0 or r.height < .001: continue
            for col, g in GEN_COLORS.items():
                if near(d['fill'], col):
                    gens.setdefault(g, {})[(round(r.x0, 3), round(r.x1, 3))] = (r.y0, r.y1)
        panel = {}
        for g, bars in gens.items():
            L = []
            for (x0, x1), (y0, y1) in sorted(bars.items()):
                L.append([float(np.polyval(ax, x0)), float(np.polyval(ax, x1)), float(np.polyval(ay, y0) - np.polyval(ay, y1))])  # log10 ppl 구간, 높이 (y0이 위, y1이 바닥)
            panel[g] = L
        res[name] = {'xcalib': xp, 'ycalib': yp, 'gens': panel}
    json.dump(res, open(out, 'w'))
    for k, v in res.items():
        print(k, 'xcal', v['xcalib'], 'ycal', v['ycalib'])
        for g, L in sorted(v['gens'].items()):
            print('  gen', g, 'bars', len(L), 'sum height', round(sum(b[2] for b in L), 3), 'xrange', round(L[0][0], 2), round(L[-1][1], 2))

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
