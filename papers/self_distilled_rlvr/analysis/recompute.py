"""Self-Distilled RLVR(arXiv:2604.03128v2) 인쇄된 표의 재계산과 통계 점검.
입력은 논문 Table 2와 Fig. 1(b) 막대 위 숫자뿐이다(문항별 결과 파일이 없고 평가 코드도 공개되지 않았다).
문항별 쌍이 없으므로
  - 비짝 두 비율 검정(보수적 상한)과 Wilson 구간,
  - McNemar 손익분기 불일치율(이 불일치율보다 낮아야 유의),
로 '가능한 범위'를 낸다. 모든 계산은 결정적이다. 출력: recompute_results.json
"""
import json, os, math
from math import sqrt
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = ['MMMU', 'MathVista', 'MathVision', 'ZeroBench', 'WeMath']
T2 = {  # Table 2 (논문 p.11)
    'Base': [62.44, 73.80, 47.37, 19.76, 54.10, 51.49],
    'GRPO': [65.11, 76.20, 48.82, 22.60, 56.57, 53.86],
    'OPSD': [63.82, 75.10, 47.53, 21.06, 54.95, 52.49],
    'SDPO': [65.11, 74.00, 47.27, 25.15, 52.19, 52.74],
    'GRPO+OPSD': [63.22, 75.90, 48.52, 22.16, 54.76, 52.91],
    'RLSD': [67.22, 78.10, 52.73, 24.85, 58.00, 56.18],
}
# 공개 벤치마크 문항 수. MMMU val 900, MathVista testmini 1000, MathVision test 3040,
# WeMath testmini 1740은 HF datasets-server(2026-12-24)로 확인. ZeroBench는 주 질문 100개와
# 하위 질문 334개(ZeroBench 논문, 이 세션에서 직접 확인하지 않음)를 둘 다 시험한다.
N = {'MMMU': 900, 'MathVista': 1000, 'MathVision': 3040, 'ZeroBench': 334, 'WeMath': 1740}
# Fig. 1(b) 막대 위 숫자(p.1, 눈으로 읽음). 평균 막대는 세 벤치마크(MMMU, MathVista, ZeroBench)의 평균
F1B = {
    'Base': [62.4, 73.8, 19.8, 52.0],
    'OPSD': [63.8, 75.1, 21.1, 53.3],
    'GRPO': [65.1, 76.2, 22.6, 54.6],
    'GRPO_2x': [67.4, 76.7, 22.3, 55.5],
    'RLSD': [67.2, 78.1, 24.9, 56.7],
}
out = {}

# ---- A. 산술
A = {}
for m, v in T2.items():
    A[m] = {'avg_printed': v[5], 'avg_recomputed': round(sum(v[:5]) / 5, 3),
            'abs_err': round(abs(sum(v[:5]) / 5 - v[5]), 3)}
out['A_avg_check'] = A
d = lambda a, b, i: round(T2[a][i] - T2[b][i], 2)
out['A_claims'] = {
    'RLSD_minus_Base_avg': d('RLSD', 'Base', 5), 'claim_4.69': 4.69,
    'RLSD_minus_GRPO_avg': d('RLSD', 'GRPO', 5), 'claim_2.32': 2.32,
    'RLSD_minus_GRPO+OPSD_avg': d('RLSD', 'GRPO+OPSD', 5), 'claim_3.27': 3.27,
    'RLSD_minus_GRPO_MathVista': d('RLSD', 'GRPO', 1), 'claim_1.9': 1.9,
    'RLSD_minus_GRPO_MathVision': d('RLSD', 'GRPO', 2), 'claim_3.91': 3.91,
    'RLSD_minus_SDPO_ZeroBench': d('RLSD', 'SDPO', 3),
    'GRPO_minus_Base_avg': d('GRPO', 'Base', 5),
    'note': 'Table 2에서 굵게 표시되지 않았으나 ZeroBench는 SDPO(25.15)가 RLSD(24.85)보다 높다',
    'RLSD_gain_share_over_GRPO_by_bench': {c: d('RLSD', 'GRPO', i) for i, c in enumerate(COLS)},
}
# GRPO 대비 RLSD의 상대/절대 이득 분해: 평균 이득 중 MathVision 기여
out['A_claims']['MathVision_share_of_avg_gain_vs_GRPO'] = round(d('RLSD', 'GRPO', 2) / 5 / (d('RLSD', 'GRPO', 5)), 3)

# ---- B. 격자 추론: 한 칸의 값 전부가 k/n*100 반올림으로 설명되는 n 후보
def consistent(vals, n):
    return all(abs(round(round(v * n / 100) / n * 100, 2) - v) < 1e-9 for v in vals)
B = {}
for i, c in enumerate(COLS):
    vals = [T2[m][i] for m in T2]
    hit = [n for n in (N[c], 100, 334, 1069, 1740, 847, 3040, 304, 6500, 5141) if consistent(vals, n)]
    per_model = {m: consistent([T2[m][i]], N[c]) for m in T2}
    small = next((n for n in range(1, 5001) if consistent(vals, n)), None)
    B[c] = {'assumed_N': N[c], 'models_consistent_with_assumed_N': per_model,
            'candidate_Ns_consistent_for_all_models': hit, 'smallest_N_<=5000_consistent_for_all': small}
out['B_denominator_check'] = B

# ---- C. 통계: RLSD vs GRPO 비짝 z, Wilson, 손익분기 불일치율, Holm
def wilson(p, n, z=1.96):
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(100 * (c - h), 2), round(100 * (c + h), 2)]

def z_unpaired(p1, p2, n):
    se = sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
    z = (p1 - p2) / se
    return z, 2 * (1 - stats.norm.cdf(abs(z))), se

def compare(a, b, label):
    rows, pvals = {}, []
    for i, c in enumerate(COLS):
        n = N[c]
        p1, p2 = T2[a][i] / 100, T2[b][i] / 100
        z, p, se = z_unpaired(p1, p2, n)
        net = (p1 - p2) * n  # b - c (순증 문항 수)
        # McNemar: (b-c)^2/(b+c) > 3.841 이면 유의 -> 불일치 쌍 수 b+c < net^2/3.841
        max_disc = net ** 2 / 3.841
        rows[c] = {'N': n, 'diff_pts': round(100 * (p1 - p2), 2), 'net_items': round(net, 1),
                   'wilson_a': wilson(p1, n), 'wilson_b': wilson(p2, n),
                   'se_diff_unpaired_pts': round(100 * se, 2), 'z_unpaired': round(z, 2), 'p_unpaired': round(p, 4),
                   'mcnemar_breakeven_discordant_items': round(max_disc, 1),
                   'mcnemar_breakeven_discordant_rate': round(max_disc / n, 3)}
        pvals.append(p)
    # Holm (5개)
    order = sorted(range(5), key=lambda k: pvals[k])
    adj, run = [None] * 5, 0
    for r, k in enumerate(order):
        run = max(run, min(1, (5 - r) * pvals[k])); adj[k] = run
    for i, c in enumerate(COLS):
        rows[c]['p_holm_unpaired'] = round(adj[i], 4)
    # 평균(벤치마크 5개의 단순 평균) 차이의 SE: 벤치마크 독립 가정, 비짝
    var = sum((T2[a][i] / 100 * (1 - T2[a][i] / 100) + T2[b][i] / 100 * (1 - T2[b][i] / 100)) / N[c] for i, c in enumerate(COLS))
    se_avg = sqrt(var) / 5
    diff_avg = (T2[a][5] - T2[b][5]) / 100
    rows['avg_of_5'] = {'diff_pts': round(100 * diff_avg, 2), 'se_unpaired_pts': round(100 * se_avg, 2),
                        'z_unpaired': round(diff_avg / se_avg, 2),
                        'ci95_pts': [round(100 * (diff_avg - 1.96 * se_avg), 2), round(100 * (diff_avg + 1.96 * se_avg), 2)]}
    return rows

C = {}
for b in ['GRPO', 'GRPO+OPSD', 'SDPO', 'OPSD', 'Base']:
    C[f'RLSD_vs_{b}'] = compare('RLSD', b, b)
C['GRPO_vs_Base'] = compare('GRPO', 'Base', 'Base')
# ZeroBench를 주 질문 100개로 보면
zb100 = {}
for b in ['GRPO', 'SDPO']:
    p1, p2 = T2['RLSD'][3] / 100, T2[b][3] / 100
    z, p, se = z_unpaired(p1, p2, 100)
    zb100[b] = {'diff_pts': round(100 * (p1 - p2), 2), 'se_pts': round(100 * se, 2), 'p_unpaired': round(p, 3)}
C['ZeroBench_if_N100'] = zb100
out['C_stats'] = C

# ---- C2. 단일 실행의 디코딩 잡음(검증 설정 T=0.7, n=1, 논문 6장이 아닌 공개 yaml 기준)
# 같은 체크포인트를 같은 문항에 다시 샘플링해도 정답이 바뀌는 문항 비율 q(가정)가 있을 때, 한 실행의 정확도 SE는
# 문항 표본 오차 + 디코딩 오차. 불일치가 있는 문항 비율 q에서 정확도 합의 분산 ~ N*q*0.25 로 보수적으로 추정.
D = {}
for q in (0.05, 0.10, 0.20):
    row = {}
    for c in COLS:
        n = N[c]
        row[c] = round(100 * sqrt(q * 0.25 / n), 2)  # 디코딩만의 SE(pts), 가정 q
    D[f'q={q}'] = row
out['C2_decoding_noise_se_pts'] = {'assumption': '문항 중 q 비율은 샘플링마다 정오가 갈리고 각 샘플은 독립 베르누이(0.5)로 근사. 논문이 q를 보고하지 않아 가정값', 'se': D}

# ---- D. Fig. 1(b) vs Table 2
E = {}
mp = {'Base': 'Base', 'OPSD': 'OPSD', 'GRPO': 'GRPO', 'RLSD': 'RLSD'}
for m, t in mp.items():
    f = F1B[m]
    e = {'fig1b_mmmu_mathvista_zerobench': f[:3], 'table2': [T2[t][0], T2[t][1], T2[t][3]],
         'fig1b_avg_label': f[3], 'avg3_from_table2': round((T2[t][0] + T2[t][1] + T2[t][3]) / 3, 2),
         'avg5_table2': T2[t][5]}
    E[m] = e
E['GRPO_2x'] = {'fig1b': F1B['GRPO_2x'], 'avg3_recomputed': round(sum(F1B['GRPO_2x'][:3]) / 3, 2)}
E['RLSD_minus_GRPO_2x_by_bench'] = {'MMMU': round(F1B['RLSD'][0] - F1B['GRPO_2x'][0], 1),
                                    'MathVista': round(F1B['RLSD'][1] - F1B['GRPO_2x'][1], 1),
                                    'ZeroBench': round(F1B['RLSD'][2] - F1B['GRPO_2x'][2], 1),
                                    'avg3': round(F1B['RLSD'][3] - F1B['GRPO_2x'][3], 1)}
E['GRPO_2x_minus_GRPO_by_bench'] = {'MMMU': round(F1B['GRPO_2x'][0] - F1B['GRPO'][0], 1),
                                    'MathVista': round(F1B['GRPO_2x'][1] - F1B['GRPO'][1], 1),
                                    'ZeroBench': round(F1B['GRPO_2x'][2] - F1B['GRPO'][2], 1)}
E['not_shown_for_GRPO_2x'] = ['MathVision', 'WeMath']
# 비짝 z: RLSD vs GRPO_2x (MMMU, MathVista, ZeroBench N=334)
zz = {}
for i, c in ((0, 'MMMU'), (1, 'MathVista'), (2, 'ZeroBench')):
    z, p, se = z_unpaired(F1B['RLSD'][i] / 100, F1B['GRPO_2x'][i] / 100, N[c])
    zz[c] = {'diff_pts': round(F1B['RLSD'][i] - F1B['GRPO_2x'][i], 1), 'z_unpaired': round(z, 2), 'p_unpaired': round(p, 3)}
E['RLSD_vs_GRPO_2x_unpaired'] = zz
out['D_fig1b_vs_table2'] = E

# ---- E. 람다 일정이 만드는 유효 가중 범위 (논문 5.1: lambda 0.5 -> 0 선형 50스텝, eps_w=0.2; 공개 스크립트는 60스텝)
def sched(decay, lam0=0.5, eps=0.2, total=200):
    lam = [lam0 * max(0.0, 1 - t / decay) for t in range(total)]
    half_range = [eps * l for l in lam]  # (1-lam)+lam*clip(w) in [1-eps*lam, 1+eps*lam]
    return {'decay_steps': decay,
            'max_multiplier_at_step0': [round(1 - half_range[0], 3), round(1 + half_range[0], 3)],
            'multiplier_half_width_at_step_25': round(half_range[min(25, total - 1)], 4),
            'steps_with_lambda_gt_0': sum(1 for l in lam if l > 0),
            'sum_of_half_width_over_200_steps': round(sum(half_range), 3),
            'fraction_of_200_steps_with_exact_GRPO_advantage': round(sum(1 for l in lam if l == 0) / total, 3)}
out['E_lambda_schedule'] = {'paper_50': sched(50), 'released_script_60': sched(60), 'constant_0.5': {
    'multiplier_range': [0.9, 1.1], 'note': 'rlsd_config.yaml에는 decay_steps가 없어 기본값 0=감쇠 없음'}}

json.dump(out, open(os.path.join(HERE, 'recompute_results.json'), 'w'), ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in ('A_claims', 'E_lambda_schedule')}, ensure_ascii=False, indent=1))
