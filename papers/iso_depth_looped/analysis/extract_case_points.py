"""논문 그림 5(plots/isoflops_trunc_hc.pdf)의 벡터 마커에서 truncated BPTT, hyperconnections 점을 읽는다 (예산 4개, r=1은 재사용)."""
import fitz, math, os, sys, json
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import extract_points as ep
SRC = os.path.join(here, '..', '.scratch', 'src', 'plots', 'isoflops_trunc_hc.pdf')
def read():
    p = fitz.open(SRC)[0]
    out = {}
    for name, (x7, x8, xl, xh) in dict(trunc=(71.1, 217.6, 40, 405), hc=(444.4, 590.9, 415, 778)).items():
        y23, y30 = 238.6, 40.5
        # 눈금: 2.3 -> y=238.6, 3.0 -> y=40.5 (간격 28.3/0.1)
        rows = []
        for d in p.get_drawings():
            if d['type'] == 'fs' and len(d['items']) == 8 and d['fill'] and d['fill'] != (1.0, 1.0, 1.0):
                cx = (d['rect'].x0 + d['rect'].x1) / 2; cy = (d['rect'].y0 + d['rect'].y1) / 2
                if not (xl <= cx <= xh): continue
                b = ep.budget_of(d['fill'])
                if b is None or b > 3: continue
                N = 10 ** (7 + (cx - x7) / (x8 - x7)) / 1e6; Lv = 2.3 + (y23 - cy) / (y23 - y30) * 0.7
                best = None
                for s, ns in ep.T7N.items():
                    for rr, nn in zip((1, 2, 4, 8), ns):
                        e = abs(math.log(N / nn))
                        if best is None or e < best[0]: best = (e, s, rr)
                rows.append(dict(b=b, s=best[1], r=best[2], L=round(Lv, 4), snap_err=round(best[0], 4), cx=round(cx, 1), cy=round(cy, 1)))
        out[name] = rows
    return out
if __name__ == '__main__':
    o = read()
    main = {(q['b'], q['s'], q['r']): q['L'] for q in ep.main()[0]}
    for k, rows in o.items():
        legend = [q for q in rows if q['snap_err'] > 0.02]
        print(k, len(rows), 'snap>0.02:', len(legend), [(q['cx'], q['cy']) for q in legend][:8])
        from collections import Counter
        print(' by r', Counter(q['r'] for q in rows if q['snap_err'] <= 0.02), 'dups', [c for c, v in Counter((q['b'], q['s'], q['r']) for q in rows).items() if v > 1][:5])
        d = [abs(q['L'] - main[(q['b'], q['s'], 1)]) for q in rows if q['r'] == 1 and (q['b'], q['s'], 1) in main and q['snap_err'] <= 0.02]
        print(' r=1 vs main: n', len(d), 'max diff', max(d) if d else None)
