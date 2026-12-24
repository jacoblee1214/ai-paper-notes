"""표 10(3시드 평균과 표준편차, C=2.15e19 최적점)으로 r=1 대비 차이를 Welch t로 확인한다. 표 12의 단일 실행은 검정하지 않는다. 결과: table10_check_results.json"""
import json, os
import numpy as np
from scipy import stats
here = os.path.dirname(os.path.abspath(__file__))
T10 = {'Validation loss': [(2.311, .001), (2.340, .001), (2.362, .002), (2.403, .003)],
       'Parametric knowledge': [(2.653, .012), (2.720, .003), (2.754, .009), (2.846, .032)],
       'Reading comprehension': [(1.352, .011), (1.362, .012), (1.355, .015), (1.394, .016)],
       'Math word problems': [(1.619, .035), (1.601, .014), (1.605, .013), (1.579, .032)],
       'Reasoning primitives': [(0.963, .029), (0.925, .041), (0.940, .051), (0.958, .035)]}
out = {}
for k, v in T10.items():
    m1, s1 = v[0]; row = {}
    for r, (m, s) in zip((2, 4, 8), v[1:]):
        se = np.sqrt(s1 ** 2 / 3 + s ** 2 / 3); d = m - m1
        df = (s1 ** 2 / 3 + s ** 2 / 3) ** 2 / ((s1 ** 2 / 3) ** 2 / 2 + (s ** 2 / 3) ** 2 / 2)
        t = d / se; p = 2 * stats.t.sf(abs(t), df)
        row[f'r{r}_vs_r1'] = dict(diff=round(d, 4), se=round(se, 4), t=round(t, 2), df=round(df, 2), p=float(p))
    # Holm over the 3 comparisons
    ps = [row[f'r{r}_vs_r1']['p'] for r in (2, 4, 8)]
    order = np.argsort(ps); holm = [None] * 3; run = 0
    for i, idx in enumerate(order):
        run = max(run, min(1, (3 - i) * ps[idx])); holm[idx] = run
    for r, h in zip((2, 4, 8), holm): row[f'r{r}_vs_r1']['p_holm3'] = float(h)
    out[k] = row
json.dump(out, open(os.path.join(here, 'table10_check_results.json'), 'w'), indent=1)
for k, row in out.items(): print(k, {a: (b['diff'], b['t'], round(b['p'], 4), round(b['p_holm3'], 4)) for a, b in row.items()})
