"""Fission-GRPO 인쇄된 표(Table 1·2·4, Fig. 3, §4.5)의 재계산과 통계 검정.
입력은 논문에 인쇄된 값뿐이다(문항별 결과 파일이 없다). 문항별 쌍이 없으므로
  - 비짝 검정(Fisher 정확 검정, Wilson 구간)과
  - 짝지음 상관 rho를 가정한 정규근사, McNemar 불일치 쌍 범위
로 '가능한 범위'를 낸다. 출력: recompute_results.json
"""
import json, math, os, itertools
from math import comb, sqrt
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__))

COLS = ['bfcl', 'base', 'miss_func', 'miss_param', 'long', 't1_retail', 't1_airline', 't2_retail', 't2_airline', 't2_telecom']
T1 = {  # 모델크기 -> 방법 -> 10칸 (논문 Table 1)
 '1.7B': {'Base': [7.80,10.00,11.00,8.00,2.50,6.1,14.0,7.9,12.0,25.0],
          'GRPO': [17.12,22.00,18.50,15.50,12.50,7.0,20.0,8.5,12.7,32.5],
          'DAPO': [16.00,22.00,17.00,14.00,11.00,8.7,18.0,6.7,14.0,28.3],
          'Dr.GRPO': [16.12,19.50,17.50,14.50,13.00,7.8,22.0,9.4,15.3,32.5],
          'Fission': [20.38,29.00,18.50,16.00,18.00,7.8,24.0,8.5,16.0,37.5]},
 '4B': {'Base': [19.37,24.50,19.00,14.50,19.50,19.1,26.0,22.8,20.0,22.5],
        'GRPO': [36.38,46.50,34.50,27.50,37.00,20.0,24.0,27.2,26.0,37.5],
        'DAPO': [38.25,48.50,36.50,28.00,40.00,21.7,32.0,28.1,24.0,30.0],
        'Dr.GRPO': [34.75,43.00,34.50,27.50,34.00,20.9,22.0,23.7,26.0,35.0],
        'AWPO': [38.75,43.00,39.50,36.50,36.00,27.0,22.0,29.8,28.0,40.0],
        'Fission': [40.87,51.50,42.50,30.50,39.00,37.4,30.0,29.0,32.0,42.5]},
 '8B': {'Base': [28.75,35.50,37.00,22.50,20.00,35.7,23.2,29.8,28.0,40.0],
        'GRPO': [42.75,50.50,41.00,36.00,43.50,39.1,36.0,28.1,26.0,52.5],
        'DAPO': [43.12,54.50,44.50,29.00,44.50,45.2,20.0,34.2,26.0,47.5],
        'Dr.GRPO': [44.88,55.00,45.00,32.50,47.00,47.0,28.0,39.5,34.0,35.0],
        'AWPO': [44.50,53.50,41.50,40.50,42.50,43.5,30.0,32.5,26.0,45.0],
        'Fission': [46.75,57.50,43.50,38.00,48.00,51.3,40.0,36.8,32.0,55.0]},
 'ext8B': {'ToolACE-2-8B': [37.00,47.00,31.00,28.00,42.00,0.9,4.0,8.2,26.7,26.7],
           'BitAgent-8B': [37.75,46.50,37.50,24.00,43.00,2.6,6.0,6.1,37.3,6.7]},
}
out = {}

# ---- A. 격자(알갱이) 추론: 칸마다 인쇄 값 전부가 k/n*100 반올림으로 설명되는 가장 작은 n
def decimals(x):
    s = repr(x); return len(s.split('.')[1]) if '.' in s else 0
def consistent(vals, n):
    for v in vals:
        d = decimals(v); ok = False
        for k in range(0, n + 1):
            if abs(round(100 * k / n, d) - v) < 1e-9: ok = True; break
        if not ok: return False
    return True
grid = {}
for ci, c in enumerate(COLS[1:], start=1):
    vals = [row[ci] for sz in T1.values() for row in sz.values()]
    ns = [n for n in range(1, 1201) if consistent(vals, n)]
    # 소수 첫째 자리 값은 n이 크면 거의 다 통과하므로, '가장 작은 n'과 '대표 후보'를 같이 적는다
    grid[c] = {'min_n': ns[0] if ns else None}
    grid[c]['consistent_among'] = [n for n in (40, 50, 60, 114, 115, 120, 150, 200, 228, 230, 342, 345) if consistent(vals, n)]
    grid[c]['values_off_grid_for'] = {str(n): [v for v in vals if not consistent([v], n)] for n in (40, 50, 114, 115) if 0 < len([v for v in vals if not consistent([v], n)]) <= 4}
out['grid'] = grid

# ---- B. BFCL Overall = 4범주 평균 (범주마다 200과제 = 800)
chk = []
for sz, d in T1.items():
    for m, r in d.items():
        mean4 = sum(r[1:5]) / 4
        chk.append({'size': sz, 'method': m, 'printed': r[0], 'mean4': round(mean4, 3), 'ok': abs(mean4 - r[0]) < 0.006})
out['overall_is_mean_of_4'] = {'all_ok': all(c['ok'] for c in chk), 'mismatch': [c for c in chk if not c['ok']]}

# ---- 통계 도구
def wilson(k, n, z=1.959964):
    p = k / n; den = 1 + z*z/n
    c = (p + z*z/(2*n)) / den; h = z*sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return [round(100*(c-h), 2), round(100*(c+h), 2)]
def fisher_p(k1, n1, k2, n2):
    return stats.fisher_exact([[k1, n1-k1], [k2, n2-k2]])[1]
def mcnemar_exact_p(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(0, k+1)) / 2**n)
def paired_range(k1, k2, n):
    """같은 n문항, 방법1 성공 k1, 방법2 성공 k2. 불일치 쌍 b(2만 성공), c(1만 성공), b-c=k2-k1.
    가능한 (b+c) 최소/최대와 그때의 McNemar 정확 p."""
    d = k2 - k1
    sgn = 1 if d >= 0 else -1; d = abs(d)
    ka, kb = (k1, k2) if sgn > 0 else (k2, k1)  # ka: 낮은 쪽 성공수
    cmin = 0
    cmax = min(ka, n - ka - d)  # c<=ka(둘다 실패 아닌 쪽), b=c+d<=n-ka
    lo = mcnemar_exact_p(d, 0); hi = mcnemar_exact_p(cmax + d, cmax)
    return {'d_tasks': sgn*d, 'min_discordant': d, 'max_discordant': 2*cmax + d, 'p_min_disc': lo, 'p_max_disc': hi}
def rho_p(p1, p2, n, rho):
    v = (p1*(1-p1) + p2*(1-p2) - 2*rho*sqrt(p1*(1-p1)*p2*(1-p2))) / n
    z = (p2 - p1) / sqrt(v) if v > 0 else float('inf')
    return 2 * (1 - stats.norm.cdf(abs(z)))
def compare(a, b, n, label):
    k1, k2 = round(a/100*n), round(b/100*n)
    r = {'label': label, 'n': n, 'a_pct': a, 'b_pct': b, 'k_a': k1, 'k_b': k2,
         'wilson_a': wilson(k1, n), 'wilson_b': wilson(k2, n), 'diff_pts': round(b - a, 3),
         'fisher_unpaired_p': fisher_p(k1, n, k2, n),
         'mcnemar_range': paired_range(k1, k2, n),
         'rho_p': {str(rho): rho_p(k1/n, k2/n, n, rho) for rho in (0.3, 0.5, 0.7)}}
    return r

# ---- C. BFCL: Fission 대 GRPO / 최강 기준선, 크기별 (n=800), 범주별 (n=200)
cmp_ = []
for sz in ('1.7B', '4B', '8B'):
    d = T1[sz]
    cmp_.append(compare(d['GRPO'][0], d['Fission'][0], 800, f'{sz} BFCL overall Fission vs GRPO'))
    best_name = max((m for m in d if m not in ('Base', 'Fission')), key=lambda m: d[m][0])
    cmp_.append(compare(d[best_name][0], d['Fission'][0], 800, f'{sz} BFCL overall Fission vs best baseline ({best_name})'))
for sz in ('1.7B', '4B', '8B'):
    for ci, c in enumerate(COLS[1:5], start=1):
        cmp_.append(compare(T1[sz]['GRPO'][ci], T1[sz]['Fission'][ci], 200, f'{sz} {c} Fission vs GRPO'))
out['bfcl_comparisons'] = cmp_
# Holm: 크기별 overall(Fission vs GRPO) 3개, 비짝 Fisher p 와 rho=0.5 p
fam = [(c['label'], c['fisher_unpaired_p'], c['rho_p']['0.5']) for c in cmp_ if c['label'].endswith('Fission vs GRPO') and 'overall' in c['label']]
def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0]*len(ps); run = 0
    for r, i in enumerate(idx):
        run = max(run, min(1, (len(ps)-r) * ps[i])); adj[i] = run
    return adj
out['holm_overall_vs_GRPO'] = {'labels': [f[0] for f in fam], 'fisher_unpaired_holm': holm([f[1] for f in fam]), 'rho05_holm': holm([f[2] for f in fam])}
# 12칸(3크기x4범주) Fission vs GRPO 부호
wins = ties = losses = 0
for sz in ('1.7B', '4B', '8B'):
    for ci in range(1, 5):
        a, b = T1[sz]['GRPO'][ci], T1[sz]['Fission'][ci]
        wins += b > a; ties += b == a; losses += b < a
out['category_signs_vs_GRPO'] = {'wins': wins, 'ties': ties, 'losses': losses,
    'sign_test_p_two_sided_ignoring_ties': 2 * sum(comb(wins+losses, i) for i in range(0, min(wins, losses)+1)) / 2**(wins+losses)}

# ---- D. TAU: 최강 기준선 대비 Fission 승패, 크기·칸별
tau_cells = []
for sz in ('1.7B', '4B', '8B'):
    d = T1[sz]
    for ci in range(5, 10):
        vals = {m: r[ci] for m, r in d.items() if m != 'Base'}
        best = max(vals.values()); who = [m for m, v in vals.items() if v == best]
        tau_cells.append({'size': sz, 'col': COLS[ci], 'fission': vals['Fission'], 'best': best, 'best_methods': who, 'fission_is_best': vals['Fission'] == best})
out['tau_cells'] = tau_cells
out['tau_fission_best_count'] = [sum(c['fission_is_best'] for c in tau_cells), len(tau_cells)]
out['tau_fission_best_count_8B'] = [sum(c['fission_is_best'] for c in tau_cells if c['size'] == '8B'), 5]
# TAU: Fission vs GRPO, 격자에서 추정한 n으로 Fisher (n은 최소 후보; 시행 수 미상이라 '하한 과제 수'로 계산하면 보수적이지 않음 -> 두 가지 n 제시)
tau_n = {'t1_retail': (115, 345), 't1_airline': (50, 150), 't2_retail': (114, 342), 't2_airline': (50, 150), 't2_telecom': (40, 120)}
tau_cmp = []
for sz in ('4B', '8B'):
    for ci in range(5, 10):
        c = COLS[ci]; a, b = T1[sz]['GRPO'][ci], T1[sz]['Fission'][ci]
        for n in tau_n[c]:
            k1, k2 = round(a/100*n), round(b/100*n)
            tau_cmp.append({'size': sz, 'col': c, 'n': n, 'grpo': a, 'fission': b, 'k': [k1, k2], 'fisher_p': fisher_p(k1, n, k2, n), 'on_grid': abs(100*k1/n - a) < 0.06 and abs(100*k2/n - b) < 0.06})
out['tau_vs_grpo'] = tau_cmp
# Holm: 4B·8B x 5칸 = 10개, 과제 수 n 기준과 3시행 가정 n 기준 각각
for label, pick in (('task_n', 0), ('trial_n', 1)):
    cells = []
    for sz in ('4B', '8B'):
        for c in COLS[5:10]:
            rows = sorted([t for t in tau_cmp if t['size'] == sz and t['col'] == c], key=lambda t: t['n'])
            cells.append((sz + ' ' + c, rows[pick]['fisher_p']))
    adj = holm([p for _, p in cells])
    out['tau_holm_' + label] = [{'cell': n, 'p': p, 'holm': a} for (n, p), a in zip(cells, adj)]
tau_gain = {}
for sz in ('1.7B', '4B', '8B'):
    g = [T1[sz]['Fission'][i] - T1[sz]['GRPO'][i] for i in range(5, 10)]
    tau_gain[sz] = {'diffs': [round(x, 2) for x in g], 'mean': round(sum(g) / 5, 2), 'positive': sum(x > 0 for x in g)}
out['tau_gain_vs_grpo'] = tau_gain
# 기준선끼리의 칸별 차이(같은 크기): 잡음 가늠자
spread = {}
for sz in ('4B', '8B'):
    rows = {m: r for m, r in T1[sz].items() if m not in ('Base', 'Fission')}
    spread[sz] = {COLS[i]: round(max(r[i] for r in rows.values()) - min(r[i] for r in rows.values()), 1) for i in range(5, 10)}
out['tau_baseline_spread'] = spread

# ---- E. Fig.3 분해: acc = o + P(err)*r  (o: 오류 없이 성공한 과제 비율, r: 오류가 한 번이라도 난 과제에서의 성공률)
order = ['miss_param', 'miss_func', 'base', 'long']
rec = {'grpo': [34.5, 35.1, 45.1, 33.3], 'fission': [34.8, 40.4, 50.6, 45.1]}
one = {'grpo': [23.0, 28.5, 31.5, 25.0], 'fission': [23.5, 29.5, 33.5, 28.5]}
acc = {m: [T1['8B'][m][COLS.index(c)] for c in order] for m in ('GRPO', 'Fission')}
dec = []
for i, c in enumerate(order):
    row = {'cat': c}
    for m, key in (('GRPO', 'grpo'), ('Fission', 'fission')):
        a, o, r = acc[m][i]/100, one[key][i]/100, rec[key][i]/100
        pe = (a - o) / r
        row[m] = {'acc': a, 'one_shot': o, 'recovery': r, 'implied_P_error': round(pe, 4),
                  'implied_P_noerror_fail': round(1 - o - pe, 4)}
    g, f = row['GRPO'], row['Fission']
    row['delta_acc'] = round(f['acc'] - g['acc'], 4)
    row['delta_one_shot'] = round(f['one_shot'] - g['one_shot'], 4)
    row['delta_Perr_times_r'] = round(f['implied_P_error']*f['recovery'] - g['implied_P_error']*g['recovery'], 4)
    # 분해: P*r 변화 = P_g*(r_f-r_g) [회복률 효과] + (P_f-P_g)*r_f [오류 빈도 효과]
    row['effect_recovery_rate'] = round(g['implied_P_error']*(f['recovery']-g['recovery']), 4)
    row['effect_error_frequency'] = round((f['implied_P_error']-g['implied_P_error'])*f['recovery'], 4)
    dec.append(row)
out['fig3_decomposition'] = dec
out['fig3_means'] = {'mean_delta_recovery_pts': round(sum(rec['fission'][i]-rec['grpo'][i] for i in range(4))/4, 3),
                     'mean_delta_one_shot_pts': round(sum(one['fission'][i]-one['grpo'][i] for i in range(4))/4, 3),
                     'mean_delta_acc_pts': round(sum(r['delta_acc'] for r in dec)/4*100, 3)}
out['fig3_decomposition_mean_pts'] = {'one_shot': round(sum(r['delta_one_shot'] for r in dec)/4*100, 2),
    'recovery_rate_effect': round(sum(r['effect_recovery_rate'] for r in dec)/4*100, 2),
    'error_frequency_effect': round(sum(r['effect_error_frequency'] for r in dec)/4*100, 2),
    'total': round(sum(r['delta_acc'] for r in dec)/4*100, 2)}
# 회복률의 표본 수: 오류가 난 과제 수 = P_err*200
for r in dec:
    for m in ('GRPO', 'Fission'):
        ne = round(r[m]['implied_P_error']*200)
        kk = round(r[m]['recovery']*ne)
        r[m]['n_error_tasks_approx'] = ne; r[m]['wilson_recovery'] = wilson(kk, max(ne, 1))

# ---- F. Table 2(정적 대 동적), Table 4(계산량 맞춤)
t2 = {'1.7B': {'GRPO': 17.12, 'Static': 17.75, 'Dynamic': 20.38}, '4B': {'GRPO': 36.38, 'Static': 37.25, 'Dynamic': 40.87}, '8B': {'GRPO': 42.75, 'Static': 44.00, 'Dynamic': 46.75}}
out['table2'] = [dict(size=s, static_minus_grpo=round(v['Static']-v['GRPO'], 2), dynamic_minus_static=round(v['Dynamic']-v['Static'], 2),
                      tasks_static_minus_grpo=round((v['Static']-v['GRPO'])*8), tasks_dynamic_minus_static=round((v['Dynamic']-v['Static'])*8),
                      p_fisher_static_vs_grpo=fisher_p(round(v['GRPO']*8), 800, round(v['Static']*8), 800),
                      p_fisher_dynamic_vs_static=fisher_p(round(v['Static']*8), 800, round(v['Dynamic']*8), 800)) for s, v in t2.items()]
t4 = {'N=3': {'GRPO': 41.75, 'Fission': 46.75}, 'N=6': {'GRPO': 43.75, 'Fission': 46.12}}
out['table4'] = {k: dict(v, diff=round(v['Fission']-v['GRPO'], 2), tasks=round((v['Fission']-v['GRPO'])*8),
                         fisher_p=fisher_p(round(v['GRPO']*8), 800, round(v['Fission']*8), 800), mcnemar_range=paired_range(round(v['GRPO']*8), round(v['Fission']*8), 800)) for k, v in t4.items()}
out['grpo_spread_across_budgets'] = {'table1_GRPO_8B': 42.75, 'table4_432upd': 41.75, 'table4_312upd': 43.75,
                                     'range_pts': 2.0, 'range_tasks_of_800': 16,
                                     'note': 'Table 1의 GRPO 예산은 논문에 없음. 같은 방법의 예산 차이만으로 최대 2.0점(16과제) 차이'}
# Fission 격차가 GRPO 예산 변동 폭과 비교
out['fission_gap_vs_grpo_best_budget'] = round(46.75 - 43.75, 2)

# ---- G. 시뮬레이터 평가 (§4.5)
out['simulator'] = {'nonleak_96_of_100_wilson': wilson(96, 100), 'leak_4_of_100_wilson': wilson(4, 100),
                    'note': '비누출 96/100은 검수자 2명 표본. judge=Claude Sonnet 4, 시뮬레이터 교사도 Claude Sonnet 4(§3.3.2). 사람 표본 100개의 최악 상한은 Wilson 위 값'}
# ---- H. 학습 규모
out['training_scale'] = {'train_instances': 630, 'batch': 8, 'steps_per_epoch': round(630/8, 2), 'standard_updates_in_sec46': 234, 'epochs_for_234': round(234*8/630, 2), 'table4_total_updates': [432, 312]}
json.dump(out, open(os.path.join(HERE, 'recompute_results.json'), 'w'), ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in ('grid', 'overall_is_mean_of_4', 'holm_overall_vs_GRPO', 'category_signs_vs_GRPO', 'tau_fission_best_count', 'tau_fission_best_count_8B', 'fig3_means', 'table4', 'table2')}, ensure_ascii=False, indent=1))
