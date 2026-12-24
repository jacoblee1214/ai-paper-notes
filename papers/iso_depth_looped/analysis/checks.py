"""식·표 검산: 파라미터 수(표 7, 각주 1, 3.1절), FLOPs 오버헤드, G.5 예(410M/580M/1B), 표 6 추론 비용, 부록 G.5.
프런티어 간격(그림 3 포물선), 적합 법칙으로 만든 계산 최적 배분과 외삽 간격. 결과: checks_results.json"""
import json, os, sys, math
import numpy as np
from scipy.optimize import minimize_scalar
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import lawlib as L, extract_points as ep
out = {}
# --- 1) 파라미터 수: 표 7 (M) 전부, 각주 1, 3.1절 s=10 ---
mx = 0.0
for s, ns in ep.T7N.items():
    for r, n in zip((1, 2, 4, 8), ns):
        no, nr = L.counts(s, r); mx = max(mx, abs((no + nr) / 1e6 - n))
out['table7_N_max_abs_diff_M'] = mx
out['footnote1_coeff'] = {r: 48 + 192 / r + 2 for r in (2, 4, 8)}
out['ratio_vs_nonlooped'] = {r: (48 + 192 / r + 2) / 240 for r in (2, 4, 8)}
out['N_s10_M'] = [sum(L.counts(10, r)) / 1e6 for r in (1, 2, 4, 8)]
# 주입 층 FLOPs 오버헤드 r/120 (식 1 주변) vs 실제 6N 기준 (주의, unembedding 제외)
ov = {}
for r in (2, 4, 8):
    no, nr = L.counts(10, r); ov[r] = (no + r * nr) / (20 * 12 * 640 ** 2) - 1
out['overhead_of_6N_only'] = ov; out['overhead_paper_r_over_120'] = {r: r / 120 for r in (2, 4, 8)}
# 총 FLOPs(주의+unembedding 포함) 오버헤드, s=34
ov2 = {}
for r in (2, 4, 8):
    ov2[r] = L.tokens(1.0, 34, 1) / L.tokens(1.0, 34, r) - 1
out['overhead_incl_attn_unembed_s34'] = ov2
# --- 2) G.5 예: r=4 ---
phi = 0.46
d = 1.0
no, nr = L.counts(1, 4)  # d=64이므로 d^2 단위로 나눔
d2 = 64 ** 2; no /= d2; nr /= d2; n1 = 240
out['G5'] = dict(unique_ratio_dropping_ni=8 / 20, unique_ratio_with_ni=(no + nr) / n1, neff_ratio_paper_formula=(4 + 4 ** phi * 4) / 20,
                 neff_ratio_with_ni=(no + 4 ** phi * nr) / n1, flops_ratio_train=(no + 4 * nr) / n1,
                 amplification_r4=4 ** phi, amplification_r8=8 ** phi, frac_of_full_r4=4 ** phi / 4,
                 M_unique_per_1B=1000 * (no + nr) / n1, M_eff_per_1B=1000 * (no + 4 ** phi * nr) / n1)
# --- 3) 표 6 (s=34): 추론 비용 재계산 ---
d = 64 * 34; V = 32064; ctx = 4096
def infer(layers, N):
    fl = 2 * N + 4 * d * ctx * layers + 2 * d * V
    kv = 2 * layers * d * 2 * ctx / 1e9
    return fl / 1e9, kv
t6 = {}
for r in (1, 2, 4, 8):
    no, nr = L.counts(34, r); fl, kv = infer(20, no + r * nr if False else no + nr)  # FLOPs는 실행 층 기준이므로 아래에서 별도 계산
    exec_par = no + r * nr
    fl = (2 * exec_par + 4 * d * ctx * 20 + 2 * d * V) / 1e9
    t6[f'iso-depth r={r}'] = dict(GFLOPs=fl, KV_GB=kv, N_M=(no + nr) / 1e6)
for r, layers, N in ((2, 36, 1146e6), (4, 68, 1146e6), (8, 132, 1146e6)):
    fl = (2 * N * 1.0 + 0) / 1e9
    # 이소 파라미터: 층 수가 layers이므로 주의 항과 파라미터 항은 층 수에 비례. 기준 N은 층당 nb로 환산
    per_layer = 12 * d * d
    fl = (2 * per_layer * layers + 4 * d * ctx * layers + 2 * d * V) / 1e9
    t6[f'iso-param r={r}'] = dict(GFLOPs=fl, KV_GB=2 * layers * d * 2 * ctx / 1e9)
out['table6_recomputed'] = t6
out['table6_paper'] = {'iso-depth r=1': (3.13, 0.71), 'iso-depth r=2': (3.16, 0.71), 'iso-depth r=4': (3.20, 0.71), 'iso-depth r=8': (3.28, 0.71),
                       'iso-param r=2': (5.55, 1.28), 'iso-param r=4': (10.37, 2.42), 'iso-param r=8': (20.00, 4.71)}
# --- 4) 프런티어 간격: (예산, r)별 log N 포물선의 최솟값 ---
rows = ep.main()[0]
fr = {}
for b in range(6):
    for r in (1, 2, 4, 8):
        pts = [(math.log(q['N_M']), q['L']) for q in rows if q['b'] == b and q['r'] == r]
        x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
        c = np.polyfit(x, y, 2)
        xv = -c[1] / (2 * c[0]); inside = x.min() <= xv <= x.max() and c[0] > 0
        Lstar = float(np.polyval(c, xv)) if inside else float(y.min())
        fr[(b, r)] = dict(Lstar=Lstar, vertex_inside=bool(inside), n=len(pts), Nstar_M=float(math.exp(xv)) if inside else None)
gap = {}
for r in (2, 4, 8):
    g = [fr[(b, r)]['Lstar'] - fr[(b, 1)]['Lstar'] for b in range(6)]
    gap[str(r)] = dict(by_budget=g, min=min(g), max=max(g), monotone_in_r_each_budget=None)
for b in range(6): pass
out['frontier_gap'] = gap
out['frontier_gap_monotone_in_r_all_budgets'] = bool(all(fr[(b, 1)]['Lstar'] < fr[(b, 2)]['Lstar'] < fr[(b, 4)]['Lstar'] < fr[(b, 8)]['Lstar'] for b in range(6)))
out['frontier_vertex_inside_count'] = int(sum(v['vertex_inside'] for v in fr.values()))
out['gap_b4_to_b5_change'] = {str(r): fr[(5, r)]['Lstar'] - fr[(4, r)]['Lstar'] for r in (1, 2, 4, 8)}
out['gap_b4_to_b5_gap_change'] = {str(r): (fr[(5, r)]['Lstar'] - fr[(5, 1)]['Lstar']) - (fr[(4, r)]['Lstar'] - fr[(4, 1)]['Lstar']) for r in (2, 4, 8)}
# --- 5) 적합 법칙(식 3)에서의 계산 최적 배분과 외삽 간격 ---
X = L.arr(L.load_main('formula'))
th, f, pred, Xs, y = L.fit(L.power, X, 1, [(-3, 3)], nstart=40)
a, al, b_, be, e, ph = th
A, B, E = math.exp(a), math.exp(b_), math.exp(e)
def Lfit(s, r, C):
    no, nr = L.counts(s, r); D = L.tokens(C, s, r)
    return E + A * ((no + r ** ph * nr) / 1e6) ** (-al) + B * (D / 1e9) ** (-be)
def opt(r, C):
    res = minimize_scalar(lambda ls: Lfit(math.exp(ls), r, C), bounds=(math.log(2), math.log(400)), method='bounded', options=dict(xatol=1e-6))
    s = math.exp(res.x); return s, res.fun
ext = {}
for C in (4.64e17, 2.15e19, 1e21, 1e22, 1e23):
    row = {}
    for r in (1, 2, 4, 8):
        s, Lv = opt(r, C); no, nr = L.counts(s, r); row[str(r)] = dict(s_star=s, N_star_M=(no + nr) / 1e6, L_star=Lv, D_star_B=L.tokens(C, s, r) / 1e9)
    row['gap'] = {str(r): row[str(r)]['L_star'] - row['1']['L_star'] for r in (2, 4, 8)}
    ext[f'{C:.3g}'] = row
out['law_optimum'] = ext
# N* ~ C^k 지수 (적합 법칙, 격자 범위 4.64e17 ~ 2.15e19)
ks = {}
for r in (1, 2, 4, 8):
    c1, c2 = 4.64e17, 2.15e19
    n1 = (lambda s: sum(L.counts(s, r)))(opt(r, c1)[0]); n2 = (lambda s: sum(L.counts(s, r)))(opt(r, c2)[0])
    d1 = L.tokens(c1, opt(r, c1)[0], r); d2 = L.tokens(c2, opt(r, c2)[0], r)
    ks[str(r)] = dict(N_exp=math.log(n2 / n1) / math.log(c2 / c1), D_exp=math.log(d2 / d1) / math.log(c2 / c1))
out['law_opt_exponents'] = ks; out['paper_fig4_exponents'] = {'1': (0.57, 0.53), '2': (0.70, 0.42), '4': (0.76, 0.37), '8': (0.67, 0.44)}
out['law_theta'] = dict(A=A, alpha=al, B=B, beta=be, E=E, phi=ph)
json.dump(out, open(os.path.join(here, 'checks_results.json'), 'w'), indent=1, default=lambda o: float(o) if hasattr(o, '__float__') else str(o))
print(json.dumps(out, indent=1, default=str)[:6500])
