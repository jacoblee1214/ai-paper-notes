"""Last Step Matters (arXiv:2608.29685) 표·그림 재계산과 단순 기준선 범위.

입력: ../paper/paper.pdf (ACL Anthology 판). 그림 곡선은 PDF 벡터 좌표에서 읽는다(extract_curves.py).
실행: OMP_NUM_THREADS=1 python3 -I recompute.py   (numpy, scipy, pymupdf 필요)
출력: recompute_results.json
공개 결과 파일이 없어 문항(궤적) 단위 재계산은 못 한다. 표본 수는 논문에 없어 가정으로 둔다(함수 인자).
"""
import json, math, os, sys
import numpy as np
from importlib.machinery import SourceFileLoader

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, '..', '.scratch'), exist_ok=True)
PDF = os.path.join(HERE, '..', 'paper', 'paper.pdf')
ec = SourceFileLoader('ec', os.path.join(HERE, 'extract_curves.py')).load_module()
import pymupdf
from scipy.stats import norm

out = {}
MODELS = ['Qwen3.5-27B', 'Qwen3.5-122B-A10B', 'GLM-4.7', 'DeepSeek-V3.2', 'Kimi K2.6']
BMS = ['BC', 'BC-zh', 'HLE']
TASKS = {'BC': 200, 'BC-zh': 289, 'HLE': 157}
ROLLOUTS = 8
ACC_T1 = {'BC': .320, 'BC-zh': .498, 'HLE': .341}      # 표 1 (5개 모델 평균인지 불분명, 아래 검사 참조)

# ---- 표 3: 단일 궤적 지표의 완료 시점 AUROC (열: 모델 x 벤치마크, 행: 지표) ----
T3_COLS = [  # (verbal, PPL, entropy, maxNLL, maxEntropy)
 (.921,.842,.702,.692,.717),(.867,.692,.689,.672,.668),(.801,.580,.667,.681,.706),
 (.904,.853,.736,.700,.714),(.864,.752,.705,.710,.708),(.763,.601,.695,.682,.679),
 (.915,.816,.692,.720,.741),(.854,.790,.748,.763,.733),(.744,.692,.695,.673,.690),
 (.906,.745,.750,.757,.701),(.860,.492,.575,.631,.613),(.862,.481,.469,.565,.618),
 (.794,.575,.607,.665,.761),(.816,.534,.548,.622,.742),(.790,.547,.669,.705,.736)]
T3 = np.array(T3_COLS)
names = ['verbal', 'PPL', 'entropy', 'maxNLL', 'maxEntropy']
out['table3_means'] = {n: round(float(T3[:, i].mean()), 4) for i, n in enumerate(names)}
out['table3_cells_below_0.5'] = [[MODELS[c // 3], BMS[c % 3], names[i], T3[c, i]] for c in range(15) for i in range(1, 5) if T3[c, i] < .5]

# ---- 그림 8: 15개 패널 곡선(>=11단계 궤적, 정규화 진행 0..100%) ----
import runpy
sys.argv = ['x', PDF, os.path.join(HERE, '..', '.scratch', 'fig8_curves.json')]
runpy.run_path(os.path.join(HERE, 'extract_fig8.py'), run_name='__main__')
F8 = json.load(open(sys.argv[2]))
verbal8 = np.array([F8[f'{m}|{b}'][0]['values'] for m in MODELS for b in BMS])   # 15 x 11 (초록 = 말한 확신)
out['fig8_verbal_mean_by_progress'] = [round(float(x), 3) for x in verbal8.mean(0)]

# ---- 그림 1: 다섯 지표 평균 곡선 ----
page = pymupdf.open(PDF)[0]
cols = {'verbal': (0.173, 0.627, 0.173), 'PPL': (0.122, 0.467, 0.706), 'entropy': (1.0, 0.498, 0.055),
        'maxNLL': (0.839, 0.153, 0.157), 'maxEntropy': (0.58, 0.404, 0.741)}
fig1 = {}
for color, pts in ec.series(page):
    for n, c in cols.items():
        if color == c:
            fig1[n] = [round(ec.to_val(y, 342.028, 236.2615, 0.5, 0.9), 3) for _, y in pts]
out['fig1_curves_read_from_pdf_vectors'] = fig1
out['fig1_vs_fig8_verbal_max_abs_diff'] = round(float(np.abs(np.array(fig1['verbal']) - verbal8.mean(0)).max()), 3)
out['fig1_max_over_metrics_at_50pct'] = max(v[5] for v in fig1.values())
out['fig1_max_over_metrics_at_90pct'] = max(v[9] for v in fig1.values())

# 표 12(모델 평균, 3개 벤치마크 거시 평균)와 그림 8 일치 검사
T12 = {'success': [.411,.394,.384,.497,.624], 'p20': [.533,.561,.576,.564,.645], 'p50': [.583,.585,.594,.561,.671],
       'p70': [.532,.593,.625,.567,.647], 'p100': [.855,.851,.852,.876,.820]}
by_model = verbal8.reshape(5, 3, 11).mean(1)
out['table12_vs_fig8'] = {k: {'table12': v, 'fig8': [round(float(by_model[i, idx]), 3) for i in range(5)]}
                          for k, v, idx in [('p20', T12['p20'], 2), ('p50', T12['p50'], 5), ('p70', T12['p70'], 7), ('p100', T12['p100'], 10)]}
out['table12_mean_success'] = round(float(np.mean(T12['success'])), 4)
out['table1_macro_acc'] = round(float(np.mean(list(ACC_T1.values()))), 4)
out['table3_vs_fig8_100pct_by_cell'] = [[MODELS[c // 3], BMS[c % 3], T3[c, 0], round(float(verbal8[c, 10]), 3)] for c in range(15)]
out['table3_vs_fig8_mean_abs_diff'] = round(float(np.abs(T3[:, 0] - verbal8[:, 10]).mean()), 4)

# ---- 확신 곡선의 평탄성: 패널별 10..90% 점의 기울기와 점 사이 흔들림(2차 차분 기반 잡음 추정) ----
x = np.arange(9)
jit = []
for r in verbal8:
    y = r[:9]
    d2 = y[2:] - 2 * y[1:-1] + y[:-2]
    jit.append(float(np.sqrt((d2 ** 2).mean() / 6)))
out['fig8_verbal_point_noise_sd_by_cell_(lower_bound)'] = [round(j, 4) for j in jit]
out['fig8_verbal_point_noise_sd_median'] = round(float(np.median(jit)), 4)

# ---- AUROC 표준오차(Hanley-McNeil)와 가정 표본 수 ----
def hm_se(auc, n_pos, n_neg):
    q1 = auc / (2 - auc); q2 = 2 * auc ** 2 / (1 + auc)
    v = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc ** 2) + (n_neg - 1) * (q2 - auc ** 2)) / (n_pos * n_neg)
    return math.sqrt(max(v, 1e-12))

def null_sd(n_pos, n_neg):
    return math.sqrt((n_pos + n_neg + 1) / (12 * n_pos * n_neg))

# 군집 설계 효과: 표 11의 난이도 3구간(성공률 .048/.503/.909)에서 과제 간 분산 비율(ICC 하한)
def icc_lower(weights, p):
    w = np.array(weights); p = np.array(p); pbar = (w * p).sum()
    return float((w * (p - pbar) ** 2).sum() / (pbar * (1 - pbar)))
P_BINS = [.048, .503, .909]
# BC 전체 성공률 .32를 맞추는 (어려움, 중간, 쉬움) 비율을 중간 비율 m으로 훑는다
def weights_for(acc, m):
    # h + e = 1-m ; .048 h + .503 m + .909 e = acc
    e = (acc - .503 * m - .048 * (1 - m)) / (.909 - .048); h = 1 - m - e
    return (h, m, e) if h >= 0 and e >= 0 else None
iccs = []
for m in np.linspace(0, .5, 26):
    w = weights_for(.32, m)
    if w: iccs.append(icc_lower(w, P_BINS))
out['icc_lower_bound_range_3bin'] = [round(min(iccs), 3), round(max(iccs), 3)]
ICC = min(iccs)
DEFF = 1 + (ROLLOUTS - 1) * ICC
out['design_effect_from_icc_lower'] = round(DEFF, 2)

def cell_ns(bm, share_ge11):
    n = TASKS[bm] * ROLLOUTS * share_ge11
    fail = 1 - ACC_T1[bm]
    return n * fail, n * (1 - fail)       # 양성(실패), 음성(성공)

def holm(ps):
    idx = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for rank, i in enumerate(idx):
        run = max(run, min(1, (m - rank) * ps[i])); adj[i] = run
    return adj

scen = {}
for share in (1.0, .5):
    for label, deff in (('iid', 1.0), ('cluster', DEFF)):
        ses50, ses100, z0, zd = [], [], [], []
        for c in range(15):
            bm = BMS[c % 3]; npos, nneg = cell_ns(bm, share)
            a50, a100 = verbal8[c, 5], verbal8[c, 10]
            s50 = hm_se(a50, npos, nneg) * math.sqrt(deff); s100 = hm_se(a100, npos, nneg) * math.sqrt(deff)
            ses50.append(s50); ses100.append(s100)
            z0.append((a50 - .5) / (null_sd(npos, nneg) * math.sqrt(deff)))
            zd.append((a100 - a50) / math.sqrt(s50 ** 2 + s100 ** 2))   # 상관 0 가정(보수적이지 않음, 아래 주석)
        p0 = 2 * (1 - norm.cdf(np.abs(z0))); pd = 2 * (1 - norm.cdf(np.abs(zd)))
        mean50 = float(verbal8[:, 5].mean())
        se_mean_indep = math.sqrt(sum(s ** 2 for s in ses50)) / 15
        se_mean_corr = float(np.mean(ses50))
        scen[f'share{share}_{label}'] = {
            'se50_by_cell': [round(s, 3) for s in ses50], 'se50_median': round(float(np.median(ses50)), 3),
            'cells_AUROC50_gt_0.5_after_Holm(of15)': int((holm(p0) < .05).sum()),
            'cells_AUROC100_gt_AUROC50_after_Holm(of15)': int((holm(pd) < .05).sum()),
            'mean50': round(mean50, 3), 'se_mean50_indep_cells': round(se_mean_indep, 4), 'se_mean50_perfectly_correlated_cells': round(se_mean_corr, 4),
            'mean50_95ci_indep': [round(mean50 - 1.96 * se_mean_indep, 3), round(mean50 + 1.96 * se_mean_indep, 3)],
            'mean50_95ci_corr': [round(mean50 - 1.96 * se_mean_corr, 3), round(mean50 + 1.96 * se_mean_corr, 3)]}
out['hanley_mcneil_scenarios'] = scen
out['assumptions'] = ('표본 수는 논문에 없음. 셀 n = 과제 수 x 8 x (>=11단계 비율 가정), 양성 = 실패, 기준률 = 표 1 (1-정확도). '
                      '군집 설계 효과는 표 11 3구간에서 ICC 하한으로 계산. 짝 차이 z는 두 곡선의 상관 0을 가정하므로 실제 짝 상관이 양이면 z는 더 커짐. '
                      '곡선 값은 PDF 벡터에서 읽었고 표 12와 최대 0.001 차이로 일치(읽기 오차 0.001 수준).')

# ---- 과제 난이도 오라클 예측기의 AUROC 범위 (표 11의 3구간 성공률로, BC 전체 성공률 .32 가정) ----
def binned_auc(w, p):
    w = np.array(w); p = np.array(p)
    fail = w * (1 - p); succ = w * p; s = 1 - p               # 점수 = 구간의 실패율
    num = 0
    for i in range(3):
        for j in range(3):
            num += fail[i] * succ[j] * (1.0 if s[i] > s[j] else 0.5 if s[i] == s[j] else 0.0)
    return float(num / (fail.sum() * succ.sum()))
aucs = []
for acc in (.32, .384, .46):
    for m in np.linspace(0, .5, 26):
        w = weights_for(acc, m)
        if w: aucs.append((acc, round(float(m), 2), round(binned_auc(w, P_BINS), 3)))
out['difficulty_oracle_3bin_auroc_range'] = [min(a[2] for a in aucs), max(a[2] for a in aucs)]
out['difficulty_oracle_note'] = ('GLM-4.7 BC 한 칸의 3구간(표 11)을 모든 칸에 일반화한 가정. 구간 안 이질성이 있으면 더 높음. '
                                 '정답 성공률을 아는 오라클이라 배포 가능한 예측기가 아니라 상한.')


# ---- 현실적인 난이도 예측기: 같은 과제의 다른 7회 시행 실패 수(떼어 놓고 예측). 3구간 모형에서 정확 계산 ----
from scipy.stats import binom
def loo_auc(w, p):
    f_dist = np.zeros(8); s_dist = np.zeros(8)       # 점수 = 다른 7회 중 실패 수(0..7)
    for wb, pb in zip(w, p):
        pm = binom.pmf(np.arange(8), 7, 1 - pb)
        f_dist[:8] += wb * (1 - pb) * pm; s_dist[:8] += wb * pb * pm
    f_dist /= f_dist.sum(); s_dist /= s_dist.sum()
    return float(sum(f_dist[i] * s_dist[j] * (1.0 if i > j else .5 if i == j else 0.0) for i in range(8) for j in range(8)))
loo = []
for m in np.linspace(0, .5, 26):
    w = weights_for(.32, m)
    if w: loo.append(round(loo_auc(w, P_BINS), 3))
out['difficulty_leave_one_rollout_out_auroc_range_3bin_BC'] = [min(loo), max(loo)]

# ---- 경로 전환 빈도와 초기 AUROC: 벤치마크 순서가 전환 빈도 순서를 따르는가 ----
early = {}
for bi, b in enumerate(BMS):
    cells = [verbal8[mi * 3 + bi] for mi in range(5)]
    early[b] = round(float(np.mean([c[2:8].mean() for c in cells])), 3)      # 20..70% 평균
out['early_auroc_20_70_by_benchmark'] = early
out['switch_prevalence_table6'] = {'BC': [.868, 8.5], 'BC-zh': [.697, 4.7], 'HLE': [.369, 1.3]}
out['early_auroc_20_70_by_model'] = {m: round(float(verbal8[mi*3:(mi+1)*3, 2:8].mean()), 3) for mi, m in enumerate(MODELS)}

# ---- 그림 6 문장에서 정밀도·재현율로 암시되는 값 ----
FAIL = .62
def implied(prec, rec, f=FAIL):
    pred_fail = f * rec / prec; pred_succ = 1 - pred_fail
    wrong_among_succ_claims = f * (1 - rec) / pred_succ
    return {'precision': prec, 'recall': rec, 'share_of_failures_with_conf>=tau': round(1 - rec, 2),
            'share_of_all_runs_confident_and_failed': round(f * (1 - rec), 3),
            'share_of_confident_(not flagged)_that_failed': round(wrong_among_succ_claims, 2)}
out['fig6_implied'] = {'p50_tau.8': implied(.68, .62), 'p50_tau.9': implied(.64, .96),
                       'p100_tau.8': implied(.95, .46), 'p100_tau.9': implied(.88, .76),
                       'note': '거시 평균(15칸)된 정밀도·재현율과 평균 실패율 .62로 만든 근사. 칸마다 기준률이 달라 오차가 있음'}


# ---- 그림 6 칸별 마커(PDF 벡터): 재현율 = 실패 중 확신 < tau 로 표시된 몫. 1-재현율 = 실패 중 확신 >= tau (거짓 확신 몫) ----
sys.argv = ['x', PDF, os.path.join(HERE, '..', '.scratch', 'fig6_points.json')]
runpy.run_path(os.path.join(HERE, 'extract_fig6.py'), run_name='__main__')
F6 = json.load(open(sys.argv[2]))
f6 = {}
for prog in (50, 100):
    for tau in (0.8, 0.9):
        pts = [p for p in F6 if p['progress'] == prog and p['tau'] == tau]
        miss = [1 - p['recall'] for p in pts]
        f6[f'p{prog}_tau{tau}'] = {'n_cells': len(pts), 'mean_recall': round(float(np.mean([p['recall'] for p in pts])), 3),
                                   'mean_precision_(left column calibration may be +0.03 high)': round(float(np.mean([p['precision'] for p in pts])), 3),
                                   'one_minus_recall_min_median_max': [round(min(miss), 3), round(float(np.median(miss)), 3), round(max(miss), 3)]}
f6['p100_tau0.9_one_minus_recall_by_model'] = {m: round(float(np.mean([1 - p['recall'] for p in F6 if p['progress'] == 100 and p['tau'] == 0.9 and p['model'] == m])), 3) for m in MODELS}
f6['p100_tau0.9_one_minus_recall_by_benchmark'] = {b: round(float(np.mean([1 - p['recall'] for p in F6 if p['progress'] == 100 and p['tau'] == 0.9 and p['shape'] == s])), 3) for b, s in zip(BMS, ['circle', 'square', 'triangle'])}
out['fig6_cell_markers'] = f6

# ---- 보정: ECE = |평균 확신 - 성공률| 인지(모든 구간이 과신) ----
out['ece_check'] = {'p50': {'mean_conf': .7705, 'ece': .4629, 'implied_success': round(.7705 - .4629, 4)},
                    'p100': {'mean_conf': .6499, 'ece': .3422, 'implied_success': round(.6499 - .3422, 4)},
                    'reported_success_at_50': .3077}
# ---- 경로 전환 탐지기 ----
P, R, ACC = .9993, .7591, .9158
out['switch_detector'] = {'F1_from_P_R': round(2 * P * R / (P + R), 4), 'reported_F1': .8628,
                          'implied_positive_rate_from_acc': round((1 - ACC) / (1 - R), 3),
                          'detected_switches_per_step_(8.5/31.6)': round(8.5 / 31.6, 3),
                          'implied_true_rate_(detected/recall)': round(8.5 / 31.6 / R, 3)}
# ---- TerminalBench 대조의 표본 ----
tb = {}
for n_pos_share in (.5, .7):
    n = 89; npos = n * n_pos_share; nneg = n - npos
    tb[f'fail_share{n_pos_share}'] = {'se_auc_0.70': round(hm_se(.70, npos, nneg), 3), 'se_auc_0.60': round(hm_se(.60, npos, nneg), 3)}
out['terminalbench_se_if_one_run_per_task'] = tb
out['terminalbench_diff_z'] = round((0.69 - 0.59) / math.sqrt(tb['fail_share0.7']['se_auc_0.70'] ** 2 + hm_se(.59, 8 * 200 * .68 * .5, 8 * 200 * .32 * .5) ** 2), 2)
# ---- 그림 5(a) 읽기 ----
out['fig5a_values_at_0_50_90_100pct'] = {'in_tool_call': [.536, .534, .621, .896], 'in_content': [.512, .534, .615, .779], 'two_stage': [.591, .655, .812, .774],
                                         'note': 'Qwen3.5-122B-A10B, BC와 BC-zh 평균. PDF 벡터에서 읽음(오차 0.001 수준). 계열 대응은 그림 5의 범례(초록 실선=In-tool-call, 주황 파선=In-content, 파란 점선=Two-stage)를 눈으로 확인'}
json.dump(out, open(os.path.join(HERE, 'recompute_results.json'), 'w'), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False)[:6000])
