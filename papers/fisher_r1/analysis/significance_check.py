"""표 1의 모델 간 차이가 표본 오차 안인지 본다. 과제별 결과가 공개되지 않아 쌍체는 가정 상관 phi로 민감도를 낸다. 모델 호출 없음."""
import json, os, math, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import stats
from table_data import *

HERE = os.path.dirname(os.path.abspath(__file__))
CELLS = [('EasyRaw_p1', 0, N_EASY), ('EasyRaw_p3', 2, N_EASY), ('EasyStrict_p1', 3, N_EASY), ('EasyStrict_p3', 5, N_EASY),
         ('HardRaw_p1', 6, N_HARD), ('HardRaw_p3', 8, N_HARD), ('HardStrict_p1', 9, N_HARD), ('HardStrict_p3', 11, N_HARD)]

def wilson(p, n, z=1.96):
    p = p / 100; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)

def paired_p(p1, p2, n, phi, deff=1.0):
    a, b = p1 / 100, p2 / 100
    va, vb = a * (1 - a), b * (1 - b)
    phimax = (min(a, b) - a * b) / math.sqrt(va * vb)
    ph = min(phi, phimax) if phi is not None else phimax
    se = math.sqrt((va + vb - 2 * ph * math.sqrt(va * vb)) / (n / deff))
    z = (a - b) / se
    return 2 * stats.norm.sf(abs(z)), z, ph

def holm(ps):
    idx = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(idx):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1, run)
    return adj

def compare(A, B, label):
    va, vb = T1[A], T1[B]; res = {}
    for scen, deff in (('iid', 1.0), ('cluster_deff1.63', 1.63)):
        for phi in (0.0, 0.3, 0.5, 0.7, None):
            ps, zs, rows = [], [], []
            for nm, o, n in CELLS:
                p, zz, ph = paired_p(va[o], vb[o], n, phi, deff)
                ps.append(p); zs.append(zz); rows.append(nm)
            adj = holm(np.array(ps))
            res[f'{scen}|phi={"max" if phi is None else phi}'] = {r: {'diff': round(va[o] - vb[o], 1), 'p': float(p), 'p_holm8': float(a)}
                                                                  for r, (nm, o, n), p, a in zip(rows, CELLS, ps, adj)}
    return res

out = {'wilson95': {}, 'comparisons': {}, 'welch_runs': {}}
for k, v in T1.items():
    out['wilson95'][k] = {nm: [round(x, 1) for x in wilson(v[o], n)] for nm, o, n in CELLS if nm.endswith('_p1')}
for A, B in (('Fisher-R1-14B', 'GPT-5.4'), ('Fisher-R1-14B', 'DeepSeek V4 Pro'), ('Fisher-R1-7B', 'GPT-5.4'),
             ('Fisher-R1-14B', 'Fisher-R1-7B'), ('Fisher-R1-14B', 'Qwen-14B+DARE'), ('Fisher-R1-7B', 'Qwen-7B+StatQA-FT'),
             ('Fisher-R1-14B', 'Qwen-2.5-Coder-14B'), ('Fisher-R1-7B', 'Qwen-2.5-Coder-7B')):
    out['comparisons'][f'{A} vs {B}'] = compare(A, B, f'{A} vs {B}')

# 실행 간 잡음만 보는 Welch (n=3 실행, 보고된 평균과 표준편차)
for A, B in (('Fisher-R1-14B', 'GPT-5.4'), ('Fisher-R1-14B', 'DeepSeek V4 Pro'), ('Fisher-R1-7B', 'GPT-5.4')):
    r = {}
    for nm, o, n in CELLS:
        if not nm.endswith('_p1'): continue
        a, b = T1[A], T1[B]
        t = stats.ttest_ind_from_stats(a[o], max(a[o + 1], 1e-9), 3, b[o], max(b[o + 1], 1e-9), 3, equal_var=False)
        r[nm] = {'diff': round(a[o] - b[o], 1), 'welch_p': float(t.pvalue)}
    out['welch_runs'][f'{A} vs {B}'] = r

# 표준편차 감소 주장: "Fisher-R1의 실행 간 표준편차가 크게 준다"
sd = {'backbone7_vs_fisher7': [], 'backbone14_vs_fisher14': []}
for nm, o, n in CELLS:
    if not nm.endswith('_p1'): continue
    sd['backbone7_vs_fisher7'].append((nm, T1['Qwen-2.5-Coder-7B'][o + 1], T1['Fisher-R1-7B'][o + 1]))
    sd['backbone14_vs_fisher14'].append((nm, T1['Qwen-2.5-Coder-14B'][o + 1], T1['Fisher-R1-14B'][o + 1]))
bb = np.array([x[1] for k in sd for x in sd[k]]); fr = np.array([x[2] for k in sd for x in sd[k]])
Fv = (bb**2).mean() / (fr**2).mean()
out['sd_claim'] = {'cells': sd, 'n_down': int((fr < bb).sum()), 'n_cells': int(len(bb)), 'rms_backbone': float(np.sqrt((bb**2).mean())),
                   'rms_fisher': float(np.sqrt((fr**2).mean())), 'F': float(Fv), 'p_one_sided': float(stats.f.sf(Fv, 2 * len(bb), 2 * len(bb)))}
# 항상 같은 값이 나오는 sd=0.0 칸(Qwen-3-32B EasyRaw 82.8±0.0)
out['zero_sd_cells'] = [(k, nm) for k, v in T1.items() for nm, o, n in CELLS if nm.endswith('_p1') and v[o + 1] == 0.0]

# 표 3: 고정 롤아웃 한 쌍의 McNemar 정확 검정 (고친 118, 도로 틀린 30 이라는 전제: 118-30 = 88 = 212-124)
b_, c_ = 118, 30
out['mcnemar_table3'] = {'b': b_, 'c': c_, 'exact_p': float(stats.binomtest(b_, b_ + c_, 0.5).pvalue), 'net_pp': (b_ - c_) / 425 * 100,
                         'odds_ratio': b_ / c_}
# 범주별 문장(Spearman 7/55→42/55, log-rank 18/35→30/35, Cox 5/20→12/20): 쌍체 하한이 없어 무쌍 Fisher 정확 검정(보수적이지 않음)
cat = {}
for k, (x, y, n) in CAT_TEXT.items():
    cat[k] = {'before': x, 'after': y, 'n': n, 'fisher_p_unpaired': float(stats.fisher_exact([[x, n - x], [y, n - y]])[1])}
out['category_claims'] = cat

# 합산 헤드라인: Fisher-R1-14B 대 DeepSeek V4 Pro 의 풀링 상대 개선과 델타법 구간 (phi=0.5 가정)
def ratio_ci(a, b, n, phi, deff):
    a, b = a / 100, b / 100
    va, vb = a * (1 - a), b * (1 - b)
    cov = phi * math.sqrt(va * vb)
    # log(a/b) 의 분산: va/(a^2 n) + vb/(b^2 n) - 2 cov/(a b n)
    v = (va / a**2 + vb / b**2 - 2 * cov / (a * b)) * deff / n
    lr = math.log(a / b); h = 1.96 * math.sqrt(v)
    return math.exp(lr - h) - 1, math.exp(lr) - 1, math.exp(lr + h) - 1
pool = lambda k: (N_EASY * T1[k][3] + N_HARD * T1[k][9]) / N_ALL
out['headline_ratio_ci'] = {f'phi={ph}|deff={d}': [round(x, 3) for x in ratio_ci(pool('Fisher-R1-14B'), pool('DeepSeek V4 Pro'), N_ALL, ph, d)]
                            for ph in (0.3, 0.5, 0.7) for d in (1.0, 1.63)}
out['headline_ratio_ci_hard'] = {f'phi={ph}|deff={d}': [round(x, 3) for x in ratio_ci(T1['Fisher-R1-14B'][9], T1['DeepSeek V4 Pro'][9], N_HARD, ph, d)]
                                 for ph in (0.3, 0.5, 0.7) for d in (1.0, 1.63)}
json.dump(out, open(os.path.join(HERE, 'significance_check_results.json'), 'w'), indent=1, ensure_ascii=False, default=float)
# 요약 출력
def show(key, scen):
    r = out['comparisons'][key][scen]
    print(key, scen, {k: (v['diff'], round(v['p'], 3), round(v['p_holm8'], 3)) for k, v in r.items()})
for key in ('Fisher-R1-14B vs GPT-5.4', 'Fisher-R1-14B vs DeepSeek V4 Pro', 'Fisher-R1-7B vs GPT-5.4', 'Fisher-R1-14B vs Fisher-R1-7B'):
    for scen in ('iid|phi=0.5', 'iid|phi=max', 'cluster_deff1.63|phi=0.5'):
        show(key, scen)
print(json.dumps(out['sd_claim'], indent=0)[:900]); print(out['zero_sd_cells']); print(out['mcnemar_table3']); print(out['category_claims'])
print(out['headline_ratio_ci']); print(out['headline_ratio_ci_hard'])
print(json.dumps(out['welch_runs'], indent=0))
