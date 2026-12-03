"""논문 PDF의 벡터 그림에서 곡선 점을 읽는다 (그림 1-5, 7, 9, 10, 15 등).
축 눈금 위치(검은 짧은 선)와 눈금 라벨 숫자로 선형 보정한다. 결과는 fig_curves.json.
사용: python3 -I extract_fig_curves.py <paper.pdf> <out.json>
"""
import sys, json, re
import pymupdf

def frames(page):
    """검은 외곽선 4개로 이루어진 축 프레임(x0,x1,y0,y1)을 찾는다."""
    v, h = [], []
    for d in page.get_drawings():
        if d['type'] == 's' and len(d['items']) == 1 and d.get('color') == (0.0, 0.0, 0.0):
            r = d['rect']
            if r.width < 0.01 and r.height > 40: v.append((r.x0, r.y0, r.y1))
            if r.height < 0.01 and r.width > 40: h.append((r.y0, r.x0, r.x1))
    out = []
    for i, (xa, ya0, ya1) in enumerate(v):
        for (xb, yb0, yb1) in v[i+1:]:
            if abs(ya0-yb0) < .1 and abs(ya1-yb1) < .1 and xb > xa+40:
                out.append((xa, xb, ya0, ya1))
    return sorted(set(out), key=lambda f: (f[2], f[0]))

def ticks(page, fr):
    x0, x1, y0, y1 = fr
    xt, yt = [], []
    for d in page.get_drawings():
        if d['type'] == 'fs' and d.get('fill') == (0.0, 0.0, 0.0):
            r = d['rect']
            if abs(r.y0 - y1) < 2.5 and x0-.5 <= r.x0 <= x1+.5 and r.width < .01: xt.append(r.x0)
            if abs(r.x1 - x0) < 2.5 and y0-.5 <= r.y0 <= y1+.5 and r.height < .01: yt.append(r.y0)
    return sorted(set(round(t, 2) for t in xt)), sorted(set(round(t, 2) for t in yt))

def label_for(words, pos, axis, fr):
    x0, x1, y0, y1 = fr
    best, bd = None, 1e9
    for w in words:
        t = w[4].replace(',', '')
        if not re.fullmatch(r'-?\d+(\.\d+)?', t): continue
        cx, cy = (w[0]+w[2])/2, (w[1]+w[3])/2
        if axis == 'y' and w[2] <= x0+1 and x0-w[2] < 25:
            d = abs(cy-pos)
        elif axis == 'x' and w[1] >= y1-1 and w[1]-y1 < 14:
            d = abs(cx-pos)
        else: continue
        if d < bd: best, bd = float(t), d
    return best if bd < 6 else None

def rfix(pos, vals, rev):
    """눈금이 등간격인데 라벨이 반올림된 축: 라벨과 일치하는 (시작, 간격) 가능 영역의 중심을 쓴다."""
    import numpy as np
    n = len(pos)
    if any(v is None for v in vals): return vals
    idx = list(range(n))
    v = list(vals)
    base = v[0]; lastv = v[-1]
    # 선형 적합 잔차가 작으면 그대로
    a = np.polyfit(idx, v, 1)
    if max(abs(np.polyval(a, idx) - np.array(v))) < 1e-6: return vals
    sols = []
    for d in np.arange(-3, 3.001, 0.01):
        if abs(d) < 0.05: continue
        for s0 in np.arange(min(v)-1, max(v)+1, 0.01):
            if all(abs(round(s0+i*d) - vv) < 1e-9 for i, vv in zip(idx, v)): sols.append((s0, d))
    if not sols: return vals
    s0 = sum(a for a, _ in sols)/len(sols); d = sum(b for _, b in sols)/len(sols)
    return [round(s0+i*d, 3) for i in idx]

def calib(pos, vals):
    pts = [(p, v) for p, v in zip(pos, vals) if v is not None]
    n = len(pts)
    mp = sum(p for p, _ in pts)/n; mv = sum(v for _, v in pts)/n
    a = sum((p-mp)*(v-mv) for p, v in pts)/sum((p-mp)**2 for p, _ in pts)
    return a, mv-a*mp, pts

def legend(page):
    sw = []
    for d in page.get_drawings():
        if d['type'] == 's' and len(d['items']) in (1, 2) and d['color'] and d['color'] not in [(0.0, 0.0, 0.0)] and max(d['color'])-min(d['color']) > .15:
            r = d['rect']
            if 5 < r.width < 20 and r.height < .5: sw.append((r.x0, r.x1, r.y0, tuple(round(c, 3) for c in d['color'])))
    words = page.get_text('words')
    out = []
    for x0, x1, y, col in sw:
        row = sorted([w for w in words if abs((w[1]+w[3])/2 - y) < 3 and w[0] > x1 and w[0]-x1 < 140], key=lambda w: w[0])
        nxt = [b[0] for b in sw if abs(b[2]-y) < 1 and b[0] > x1]
        lim = min(nxt) if nxt else 1e9
        txt = ' '.join(w[4] for w in row if w[0] < lim)
        out.append({'x': round(x0, 1), 'y': round(y, 1), 'color': list(col), 'label': txt})
    return out

def main(pdf, out):
    doc = pymupdf.open(pdf); res = []
    for pno in [3, 4, 5, 6, 7, 8, 22, 23, 24, 25, 26, 27]:
        page = doc[pno]; words = page.get_text('words')
        for fi, fr in enumerate(frames(page)):
            xt, yt = ticks(page, fr)
            if len(xt) < 2 or len(yt) < 2: continue
            xl = [label_for(words, p, 'x', fr) for p in xt]
            yl = [label_for(words, p, 'y', fr) for p in yt]
            if sum(v is not None for v in xl) < 2 or sum(v is not None for v in yl) < 2: continue
            yl = rfix(yt, yl, False); xl = rfix(xt, xl, False)
            ax, bx, xp = calib(xt, xl); ay, by, yp = calib(yt, yl)
            curves = []
            for d in page.get_drawings():
                if d['type'] != 's' or len(d['items']) < 8: continue
                r = d['rect']
                cx, cy = (r.x0+r.x1)/2, (r.y0+r.y1)/2
                if not (fr[0] <= cx <= fr[1] and fr[2] <= cy <= fr[3]): continue
                pts = []
                for it in d['items']:
                    if it[0] == 'l':
                        if not pts: pts.append(it[1])
                        pts.append(it[2])
                    elif it[0] == 'c':
                        if not pts: pts.append(it[1])
                        pts.append(it[4])
                curves.append({'color': [round(c, 3) for c in d['color']], 'width': round(d.get('width') or 0, 2),
                               'pts': [[round(ax*p.x+bx, 4), round(ay*p.y+by, 4)] for p in pts]})
            bars = []
            for d in page.get_drawings():
                if d['type'] in ('f', 'fs') and d.get('fill') and len(d['items']) == 1 and d['items'][0][0] in ('re', 'qu'):
                    r = d['rect']; cx = (r.x0+r.x1)/2
                    if fr[0] < cx < fr[1] and fr[2]-1 <= r.y0 <= fr[3]+1 and r.y1 >= fr[3]-1 and 2 < r.width < 40 and max(d['fill'])-min(d['fill']) > .1:
                        bars.append({'x': round(cx, 1), 'color': [round(c, 3) for c in d['fill']], 'top': round(ay*r.y0+by, 3)})
            res.append({'bars': sorted(bars, key=lambda b: b['x']), 'page': pno+1, 'frame_idx': fi, 'frame': [round(v, 1) for v in fr], 'xticks': xp, 'yticks': yp, 'curves': curves, 'legend': legend(page)})
    json.dump(res, open(out, 'w'))
    for r in res:
        if not r['curves'] and not r['bars']: continue
        print('p', r['page'], r['frame_idx'], r['frame'], 'x', [v for _, v in r['xticks']], 'y', [v for _, v in r['yticks']], 'ncurves', len(r['curves']), 'nbars', len(r['bars']))

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
