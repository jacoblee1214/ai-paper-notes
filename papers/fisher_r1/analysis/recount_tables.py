"""논문 표의 내부 정합성 재계산(산술, 불가능한 값, 헤드라인 문장 대조). 모델 호출 없음."""
import json, os, math, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import binom
from table_data import *

HERE = os.path.dirname(os.path.abspath(__file__))
out = {}
names = {0: 'EasyRaw', 3: 'EasyStrict', 6: 'HardRaw', 9: 'HardStrict'}

# 1. 이산성: pass@3 은 k/203 또는 k/222 인가, pass@1은 (k1+k2+k3)/(3n) 인가
def near_int(x, n, tol=0.06):
    v = x / 100 * n
    return abs(v - round(v)) < tol + 0.005 * n / 100 * 0  # 반올림 0.05%p = n*0.0005
disc = {'pass3_bad': [], 'pass1_bad': []}
for tab, T in (('T1', T1), ('T2', T2), ('T6', T6)):
    for k, v in T.items():
        for off, n in ((0, N_EASY), (3, N_EASY), (6, N_HARD), (9, N_HARD)):
            p1, sd, p3 = v[off:off + 3]
            # 소수 한 자리 반올림 오차 0.05%p -> 개수로 n*0.0005
            tol = n * 0.0005 + 1e-9
            k3 = p3 / 100 * n
            if abs(k3 - round(k3)) > tol: disc['pass3_bad'].append((tab, k, names[off], p3, round(k3, 2)))
            k1 = p1 / 100 * n * 3
            if abs(k1 - round(k1)) > 3 * tol: disc['pass1_bad'].append((tab, k, names[off], p1, round(k1, 2)))
out['discreteness'] = disc

# 2. 부등식: Strict<=Raw, pass@3>=pass@1, T6 Strict>=T1 Strict, T6 Raw = T1 Raw
viol = []
for tab, T in (('T1', T1), ('T2', T2), ('T6', T6)):
    for k, v in T.items():
        for r, s in ((0, 3), (6, 9)):
            if v[s] > v[r] + 1e-9: viol.append((tab, k, 'strict1>raw1', v[s], v[r]))
            if v[s + 2] > v[r + 2] + 1e-9: viol.append((tab, k, 'strict3>raw3', v[s + 2], v[r + 2]))
        for o in (0, 3, 6, 9):
            if v[o + 2] < v[o] - 1e-9: viol.append((tab, k, 'pass3<pass1', names[o], v[o], v[o + 2]))
for k, v6 in T6.items():
    v1 = T1[k]
    for o in (3, 9):
        if v6[o] < v1[o]: viol.append(('T6<T1', k, names[o], v6[o], v1[o]))
    for o in (0, 6):
        if v6[o:o+3] != v1[o:o+3]: viol.append(('Raw differs', k, names[o]))
# T2 와 T1 같은 행
for k1, k2 in (('Qwen-2.5-Coder-7B', 'Qwen-2.5-Coder-7B'), ('+SFT+DAPO', 'Fisher-R1-7B')):
    if T2[k1] != T1[k2]: viol.append(('T2!=T1', k1))
out['violations'] = viol

# 3. 풀링(425과제 가중) 수치
def pooled(v, off):
    return (N_EASY * v[off] + N_HARD * v[off + 6 - 0 + 0 - 0 if False else off + 6]) / N_ALL
pool = {}
for k, v in T1.items():
    pool[k] = {'raw_p1': (N_EASY * v[0] + N_HARD * v[6]) / N_ALL, 'strict_p1': (N_EASY * v[3] + N_HARD * v[9]) / N_ALL,
               'raw_p3': (N_EASY * v[2] + N_HARD * v[8]) / N_ALL, 'strict_p3': (N_EASY * v[5] + N_HARD * v[11]) / N_ALL}
out['pooled_table1'] = pool

# 4. 초록 헤드라인: "DeepSeek-V4-Pro 대비 단일 시행 21% 평균 상대 개선, 가장 어려운 과제에서 최대 26%"
f = T1['Fisher-R1-14B']; d = T1['DeepSeek V4 Pro']
rel = {
 'easy_strict_p1': f[3] / d[3] - 1, 'hard_strict_p1': f[9] / d[9] - 1,
 'easy_raw_p1': f[0] / d[0] - 1, 'hard_raw_p1': f[6] / d[6] - 1,
 'pooled_strict_p1': pool['Fisher-R1-14B']['strict_p1'] / pool['DeepSeek V4 Pro']['strict_p1'] - 1,
 'pooled_raw_p1': pool['Fisher-R1-14B']['raw_p1'] / pool['DeepSeek V4 Pro']['raw_p1'] - 1,
 'mean_of_split_strict': ((f[3] / d[3] - 1) + (f[9] / d[9] - 1)) / 2,
 'mean_of_all4_p1': np.mean([f[o] / d[o] - 1 for o in (0, 3, 6, 9)]),
}
out['headline_relative'] = rel
# GPT-5.4 대비 같은 계산
g = T1['GPT-5.4']
out['vs_gpt54_relative'] = {'pooled_strict_p1': pool['Fisher-R1-14B']['strict_p1'] / pool['GPT-5.4']['strict_p1'] - 1,
                            'pooled_raw_p1': pool['Fisher-R1-14B']['raw_p1'] / pool['GPT-5.4']['raw_p1'] - 1}

# 5. 본문 문장 "모든 Strict 지표에서 DeepSeek V4 Pro, GPT-OSS, Qwen3-Coder-30B, Qwen3-32B를 이긴다" 점검 (두 모델)
claim = {}
for fk in ('Fisher-R1-7B', 'Fisher-R1-14B'):
    fv = T1[fk]
    for ok in ('DeepSeek V4 Pro', 'GPT-OSS-120B', 'Qwen-3-Coder-30B', 'Qwen-3-32B'):
        ov = T1[ok]
        claim[f'{fk} vs {ok}'] = [round(fv[o] - ov[o], 1) for o in (3, 5 if False else 5, 9, 11)]
out['strict_diffs_vs_large_open (EasyS p1,p3? see keys)'] = None
claim = {}
for fk in ('Fisher-R1-7B', 'Fisher-R1-14B'):
    fv = T1[fk]
    for ok in ('GPT-5.4', 'DeepSeek V4 Pro', 'GPT-OSS-120B', 'Qwen-3-Coder-30B', 'Qwen-3-32B'):
        ov = T1[ok]
        claim[f'{fk} vs {ok}'] = {'EasyStrict_p1': round(fv[3] - ov[3], 1), 'EasyStrict_p3': round(fv[5] - ov[5], 1),
                                  'HardStrict_p1': round(fv[9] - ov[9], 1), 'HardStrict_p3': round(fv[11] - ov[11], 1),
                                  'EasyRaw_p1': round(fv[0] - ov[0], 1), 'HardRaw_p1': round(fv[6] - ov[6], 1)}
out['diffs_fisher_vs_others'] = claim
out['fisher_wins_all4_strict_vs_open4'] = {
    f'{fk} vs {ok}': all(v > 0 for kk, v in claim[f'{fk} vs {ok}'].items() if 'Strict' in kk)
    for fk in ('Fisher-R1-7B', 'Fisher-R1-14B') for ok in ('DeepSeek V4 Pro', 'GPT-OSS-120B', 'Qwen-3-Coder-30B', 'Qwen-3-32B')}

# 6. Raw에서 GPT-5.4 대비
out['fisher14_vs_gpt54_raw'] = {'Easy_p1': f[0] - g[0], 'Easy_p3': f[2] - g[2], 'Hard_p1': f[6] - g[6], 'Hard_p3': f[8] - g[8]}

# 7. 표 3 정합
a, b = T3['strict_success']
t3 = {'strict_pct': (a / 425 * 100, b / 425 * 100), 'op_pct': (185 / 425 * 100, 36 / 425 * 100), 'meth_pct': (50 / 425 * 100, 29 / 425 * 100),
      'change_pp': (b - a) / 425 * 100, 'regressions_if_118_fixed': FAIL_TEXT['corrected'] - (b - a),
      'remaining_fail': 425 - b, 'clean_perturbed_check': {}}
for lab, tot in (('base', a), ('fisher', b)):
    cl, pe = T3['clean_strict'], T3['perturbed_strict']
    i = 0 if lab == 'base' else 1
    t3['clean_perturbed_check'][lab] = (cl[i] / 100 * 334 + pe[i] / 100 * 91, tot)  # 전략: 매니페스트 교란 91, 비교란 334
# 표 1 평균과 표 3 고정 롤아웃 비교, 및 표 1 세 실행 중 최대 가능한 풀링 Strict
def max_run(p1, sd, n, pop=False):
    # 세 실행의 평균이 p1, 표준편차가 sd 일 때 한 실행이 가질 수 있는 최댓값(표본표준편차 n-1 또는 모표준편차)
    return p1 + sd * (2 / math.sqrt(3) if not pop else math.sqrt(2))
for lab, key in (('base', 'Qwen-2.5-Coder-7B'), ('fisher', 'Fisher-R1-7B')):
    v = T1[key]
    t3.setdefault('table1_pooled_mean', {})[lab] = (N_EASY * v[3] + N_HARD * v[9]) / N_ALL
    for pop in (False, True):
        e = max_run(v[3], v[4], N_EASY, pop); h = max_run(v[9], v[10], N_HARD, pop)
        t3.setdefault('max_feasible_run_pooled', {}).setdefault(lab, {})['pop' if pop else 'sample'] = (N_EASY * e + N_HARD * h) / N_ALL
t3['table3_strict_pct'] = {'base': a / 425 * 100, 'fisher': b / 425 * 100}
# 실행별 비율이 k/n 격자일 때의 하한 보정: 반올림 ±0.05%p 허용
out['table3'] = t3

# 8. 범주별 문장 비율
out['category_fractions'] = {k: (x / n, y / n) for k, (x, y, n) in CAT_TEXT.items()}
# 매니페스트 범주 크기와 일치?
out['category_sizes_manifest_match'] = {'spearman': 55, 'log_rank': 35, 'cox': 20}

# 9. 표 2 절제: 상호작용
t = T2
ab = {}
for o, nm in ((3, 'EasyStrict'), (9, 'HardStrict'), (0, 'EasyRaw'), (6, 'HardRaw')):
    base, dapo, sft, both = t['Qwen-2.5-Coder-7B'][o], t['+DAPO'][o], t['+SFT'][o], t['+SFT+DAPO'][o]
    ab[nm] = {'dapo_only_gain': dapo - base, 'sft_only_gain': sft - base, 'both_gain': both - base,
              'additive_pred': (dapo - base) + (sft - base), 'interaction': (both - base) - ((dapo - base) + (sft - base))}
out['ablation_interaction'] = ab

# 10. 과제별 일관성: 3회 중 일부만 성공한 과제 비율의 하한 = pass@3 - pass@1 (상한 3배)
mixed = {}
for k in ('GPT-5.4', 'DeepSeek V4 Pro', 'Qwen-2.5-Coder-7B', 'Fisher-R1-7B', 'Qwen-2.5-Coder-14B', 'Fisher-R1-14B'):
    v = T1[k]
    mixed[k] = {nm: round(v[o + 2] - v[o], 1) for nm, o in (('EasyRaw', 0), ('EasyStrict', 3), ('HardRaw', 6), ('HardStrict', 9))}
out['mixed_outcome_lower_bound_pp'] = mixed
# 11. 표 3 분해: 고정 롤아웃의 실패 칸 이동
b = dict(success=124, op=185, method=50); f = dict(success=212, op=36, method=29)
b['other'] = 425 - sum(b.values()); f['other'] = 425 - sum(f.values())
out['table3_flow'] = {'base': b, 'fisher': f, 'delta': {k: f[k] - b[k] for k in b},
                      'fisher_remaining_213_split': {'operational': 36, 'method': 29, 'other_design_spec(78-29)': 78 - 29, 'perturbation_or_data_quality': 65,
                                                     'unlabeled': 213 - 36 - 29 - (78 - 29) - 65}}
# 12. 표 1의 주요 점수가 상수 정책 바닥 위/아래인지 (pass@1)
import json as _j
pm = _j.load(open(os.path.join(HERE, 'pbench_manifest_results.json')))
fl = {'EasyRaw': 100 * pm['const_raw']['Easy']['always_reject'], 'HardRaw': 100 * pm['const_raw']['Hard']['always_fail'],
      'EasyStrict': 100 * pm['const_strict_cv']['Easy']['mean'], 'HardStrict': 100 * pm['const_strict_cv']['Hard']['mean']}
rel = {}
for k, v in T1.items():
    rel[k] = {nm: round(v[o] - fl[nm], 1) for nm, o in (('EasyRaw', 0), ('EasyStrict', 3), ('HardRaw', 6), ('HardStrict', 9))}
out['pass1_minus_constant_floor'] = {'floors': {k: round(x, 1) for k, x in fl.items()}, 'margins': rel}

json.dump(out, open(os.path.join(HERE, 'recount_tables_results.json'), 'w'), indent=1, ensure_ascii=False, default=float)
print(json.dumps(out, indent=1, ensure_ascii=False, default=float))
