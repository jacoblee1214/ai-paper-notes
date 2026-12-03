"""논문 표 3·4·5를 옮겨 적어 일관성, 표본 오차, 단순 기준선과의 비교를 계산한다.

모델·API 호출 없음. 개별 예측이 공개되지 않아 (모델, 궤적) 단위 짝지음 검정(McNemar)은 못 하고,
표 값에서 (a) 프레임워크별 n으로 매크로 평균의 표준오차를 구하고 (b) 두 모델 차이를 비짝(상관 0)과
"상관 0.5" 두 가정으로 z 검정한다. 비짝은 같은 궤적을 쓰는 실제 비교보다 보수적이다.
입력: analysis/hf_split_counts.json, analysis/release_stats_results.json. 출력: recompute_results.json
"""
import json, math, os, itertools, statistics as S

HERE = os.path.dirname(os.path.abspath(__file__))
counts = json.load(open(os.path.join(HERE, 'hf_split_counts.json')))
rel = json.load(open(os.path.join(HERE, 'release_stats_results.json')))
OUT = {}

def ncdf(z): return 0.5 * (1 + math.erf(z / math.sqrt(2)))
def p2(z): return 2 * (1 - ncdf(abs(z)))
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h
def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i]); out = [None] * len(ps); run = 0
    for r, i in enumerate(idx):
        run = max(run, (len(ps) - r) * ps[i]); out[i] = min(1, run)
    return out

# ---------------- 표 3: 사람 검토 ----------------
t3 = {}
for name, pct, n in [('step', 94.0, 100), ('error_family', 90.0, 100), ('no_clear', 2.0, 100)]:
    k = round(pct * n / 100); lo, hi = wilson(k, n); t3[name] = {'k': k, 'n': n, 'wilson95': [100 * lo, 100 * hi]}
# 에이전트 수준은 다중 에이전트 궤적만. 100건 중 다중 에이전트 비율(그림 3: 24%)로 n 추정, 민감도
t3['agent_sensitivity'] = {}
for n in (20, 24, 30):
    k = round(0.9 * n); lo, hi = wilson(k, n); t3['agent_sensitivity'][str(n)] = {'k': k, 'wilson95': [100 * lo, 100 * hi]}
OUT['table3_human_review'] = t3

# ---------------- 표 4 ----------------
M4 = {  # 모델: {모달리티: [Agent, Step, Error, Joint]}
 'GPT-5.4': {'text': [55.7, 72.3, 15.3, 21.3], 'image': [67.7, 65.2, 26.5, 30.2], 'video': [85.1, 60.5, 33.8, 21.6]},
 'Claude Sonnet 4.6': {'text': [54.9, 69.8, 19.1, 22.4], 'image': [67.5, 63.8, 29.5, 29.6], 'video': [79.8, 64.4, 37.4, 26.4]},
 'Gemini 3 Flash': {'text': [52.1, 71.2, 16.2, 17.3], 'image': [62.5, 63.9, 26.0, 29.6], 'video': [74.4, 59.8, 40.0, 23.0]},
 'Grok 4.1': {'text': [51.1, 65.9, 18.6, 19.9], 'image': [67.7, 60.5, 21.4, 26.4], 'video': [70.1, 53.4, 36.7, 23.8]},
 'gpt-oss-120b': {'text': [48.4, 63.9, 10.8, 16.2]},
 'GLM-5': {'text': [54.9, 71.1, 22.2, 25.3]},
 'DeepSeek-V4-pro': {'text': [52.0, 68.7, 16.6, 17.5]},
 'Gemma 4': {'text': [52.8, 68.4, 16.1, 17.1], 'image': [69.0, 62.6, 19.1, 24.3], 'video': [71.5, 58.7, 35.7, 27.7]},
 'Llama-4 Maverick': {'text': [51.9, 66.7, 20.6, 16.5], 'image': [61.0, 54.9, 20.6, 19.0], 'video': [79.8, 59.5, 36.4, 30.4]},
 'Qwen3.5-122B': {'text': [57.5, 73.9, 17.0, 21.6], 'image': [70.4, 60.9, 21.8, 24.5], 'video': [74.9, 60.3, 35.2, 16.1]},
}
AX = ['Agent', 'Step', 'Error', 'Joint']
res4 = {}
# (a) 열 최댓값과 본문 주장
best = {}
for mod in ('text', 'image', 'video'):
    for j, ax in enumerate(AX):
        vals = {m: v[mod][j] for m, v in M4.items() if mod in v}
        top = max(vals, key=vals.get); best[f'{mod}.{ax}'] = {'best': top, 'value': vals[top], 'n_models': len(vals)}
res4['column_best'] = best
res4['claims'] = {
    'Qwen leads Agent (text, image, video)': [best[f'{m}.Agent']['best'] for m in ('text', 'image', 'video')],
    'GPT-5.4 strongest on Step (text, image, video)': [best[f'{m}.Step']['best'] for m in ('text', 'image', 'video')],
    'GLM-5 highest Joint on text': best['text.Joint']['best'],
    'intro: best model 73.9 step on text but only 22.2 Error (different models)': [best['text.Step']['best'], best['text.Error']['best']],
}
# (b) 그림 4a: 모델 평균
res4['figure4a_means'] = {mod: {ax: round(S.mean(v[mod][j] for v in M4.values() if mod in v), 2) for j, ax in enumerate(AX)} for mod in ('text', 'image', 'video')}
res4['figure4a_paper'] = {'step': {'text': 69, 'image': 62, 'video': 60}, 'mode': {'text': 17, 'image': 24, 'video': 37}, 'joint': {'text': 20, 'image': 26, 'video': 24}}
res4['joint_le_step_all_cells'] = all(v[m][3] <= v[m][1] for v in M4.values() for m in v)

# (c) 매크로 평균의 표준오차 (프레임워크별 n, 셀 값을 p로 가정)
def fw_n(split, only=None):
    f = counts[split]['framework']; return {k: n for k, n in f.items() if (only is None or k in only)}
N_STEP = {'text': list(fw_n('text').values()), 'image': list(fw_n('image').values()), 'video': list(fw_n('video').values())}
N_AGENT = {'text': list(fw_n('text', {'debate', 'dylan', 'macnet', 'magentic-one', 'metagpt'}).values()),
           'image': list(fw_n('image', {'debate'}).values()), 'video': list(fw_n('video', {'dvd'}).values())}
def se_macro(p, ns):
    p = p / 100; return 100 * math.sqrt(p * (1 - p) * sum(1 / n for n in ns)) / len(ns)
res4['se_macro_pp'] = {}
for mod in ('text', 'image', 'video'):
    for ax, ns in (('Agent', N_AGENT[mod]), ('Step', N_STEP[mod])):
        j = AX.index(ax); ps = [v[mod][j] for v in M4.values() if mod in v]
        ses = [se_macro(p, ns) for p in ps]
        res4['se_macro_pp'][f'{mod}.{ax}'] = {'n_per_framework': ns, 'se_mean': S.mean(ses), 'ci95_halfwidth': 1.96 * S.mean(ses)}

# (d) 최고 모델과의 차이 검정(Holm 9~6개). 비짝(rho=0)과 rho=0.5
def vs_best(mod, ax, rho):
    j = AX.index(ax); ns = (N_AGENT if ax == 'Agent' else N_STEP)[mod]
    vals = {m: v[mod][j] for m, v in M4.items() if mod in v}; top = max(vals, key=vals.get)
    ps = []; names = []
    for m, x in vals.items():
        if m == top: continue
        se = math.sqrt(se_macro(vals[top], ns) ** 2 + se_macro(x, ns) ** 2 - 2 * rho * se_macro(vals[top], ns) * se_macro(x, ns))
        ps.append(p2((vals[top] - x) / se)); names.append(m)
    hp = holm(ps)
    return {'top': top, 'indistinguishable_from_top': [n for n, p in zip(names, hp) if p >= 0.05],
            'significantly_lower': [n for n, p in zip(names, hp) if p < 0.05]}
res4['vs_best'] = {f'{mod}.{ax}': {f'rho={r}': vs_best(mod, ax, r) for r in (0.0, 0.5)} for mod in ('text', 'image', 'video') for ax in ('Agent', 'Step')}

# (e) 단순 기준선과 비교 (공개 text·video 분할에서 표본 내 규칙. 평가 집합은 전체 12,326건이라 같은 값은 아님)
b = rel['baselines']; vl = rel['video_last_step_rule']
txt_multi_pooled = sum(rel['framework_stats'][f]['n'] * rel['framework_stats'][f]['agent_majority_share'] for f in ('debate', 'dylan', 'macnet', 'magentic-one', 'metagpt')) / sum(rel['framework_stats'][f]['n'] for f in ('debate', 'dylan', 'macnet', 'magentic-one', 'metagpt'))
cmp = {}
for mod in ('text', 'video'):
    for j, ax in ((0, 'Agent'), (1, 'Step'), (2, 'Error')):
        vals = [v[mod][j] for v in M4.values() if mod in v]
        cmp[f'{mod}.{ax}'] = {'models_min': min(vals), 'models_max': max(vals)}
cmp['text.Agent']['baseline_majority_agent_macro'] = 100 * b['text']['who_macro']
cmp['text.Agent']['baseline_majority_agent_pooled'] = 100 * txt_multi_pooled
cmp['text.Step']['baseline_modal_step_macro'] = 100 * b['text']['when_modal_macro']
cmp['text.Error']['baseline_framework_majority_macroF1'] = 100 * b['text']['what_fw_majority_macroF1']
cmp['video.Agent']['baseline_majority_agent'] = 100 * b['video']['who_macro']
cmp['video.Step']['baseline_last_step_macro'] = 100 * vl['macro_over_dvd_eva']
cmp['video.Step']['baseline_last_step_pooled'] = 100 * vl['pooled']
cmp['video.Error']['baseline_framework_majority_macroF1'] = 100 * b['video']['what_fw_majority_macroF1']
cmp['video.Agent']['n_models_below_baseline'] = sum(v['video'][0] < 100 * b['video']['who_macro'] for v in M4.values() if 'video' in v)
cmp['text.Agent']['n_models_below_baseline_macro'] = sum(v['text'][0] < 100 * b['text']['who_macro'] for v in M4.values())
cmp['video.Step']['n_models_above_last_step_macro'] = sum(v['video'][1] > 100 * vl['macro_over_dvd_eva'] for v in M4.values() if 'video' in v)
cmp['text.Step']['n_models_above_modal_macro'] = sum(v['text'][1] > 100 * b['text']['when_modal_macro'] for v in M4.values())
res4['vs_simple_baselines'] = cmp
OUT['table4'] = res4

# ---------------- 표 5 (소집합 1,444건, 세 모달리티 평균) ----------------
M5 = {  # 모델: [AAO(A,S,E,J), SBS, BS]
 'GPT-5.4': [[57.6, 65.5, 24.9, 25.0], [43.9, 55.8, 19.6, 17.9], [61.8, 62.8, 23.0, 25.0]],
 'Claude Sonnet 4.6': [[55.0, 64.1, 26.3, 22.8], [54.0, 54.1, 20.3, 19.6], [51.7, 57.7, 21.0, 20.8]],
 'Gemini 3 Flash': [[50.7, 63.9, 26.5, 21.3], [52.5, 54.0, 22.5, 19.1], [48.5, 59.7, 22.2, 21.0]],
 'Grok 4.1': [[57.4, 57.9, 28.3, 23.9], [43.9, 56.2, 25.5, 19.4], [53.2, 54.2, 28.1, 21.3]],
 'gpt-oss-120b': [[45.4, 62.6, 10.0, 14.8], [38.7, 51.8, 15.0, 13.4], [43.7, 54.7, 13.8, 13.5]],
 'GLM-5': [[49.6, 67.4, 20.5, 20.0], [49.0, 63.0, 21.0, 20.3], [50.3, 63.6, 21.9, 19.2]],
 'DeepSeek-V4-pro': [[48.7, 66.2, 16.2, 17.4], [48.8, 62.3, 14.9, 15.5], [35.9, 47.1, 15.2, 11.6]],
 'Gemma 4': [[54.4, 59.7, 24.0, 21.1], [44.8, 51.4, 22.1, 15.8], [56.4, 58.9, 22.6, 20.6]],
 'Llama-4 Maverick': [[60.4, 61.0, 25.1, 21.1], [50.5, 51.1, 17.9, 15.3], [52.4, 53.1, 14.2, 14.1]],
 'Qwen3.5-122B': [[63.2, 63.5, 23.1, 22.1], [47.7, 56.1, 23.1, 17.3], [56.3, 59.0, 23.4, 18.3]],
}
res5 = {}
strict = {a: 0 for a in ('AAO', 'SBS', 'BS')}; ties = []
for m, (a, s, bsr) in M5.items():
    js = {'AAO': a[3], 'SBS': s[3], 'BS': bsr[3]}; mx = max(js.values()); w = [k for k, v in js.items() if v == mx]
    if len(w) == 1: strict[w[0]] += 1
    else: ties.append((m, w))
res5['joint_strict_winner_counts'] = strict; res5['joint_ties'] = ties
res5['mean_step_AAO_minus_SBS_pp'] = S.mean(v[0][1] - v[1][1] for v in M5.values())
res5['mean_step_AAO_minus_BS_pp'] = S.mean(v[0][1] - v[2][1] for v in M5.values())
res5['mean_joint_by_protocol'] = {k: S.mean(v[i][3] for v in M5.values()) for i, k in enumerate(('AAO', 'SBS', 'BS'))}
res5['n_models_AAO_step_gt_SBS'] = sum(v[0][1] > v[1][1] for v in M5.values())
res5['n_models_AAO_joint_gt_SBS'] = sum(v[0][3] > v[1][3] for v in M5.values())
# 소집합 표준오차: 1,444건, 모달리티 비율 51/42/7, 세 모달리티 매크로 평균
n_mod = [round(1444 * q) for q in (.51, .42, .07)]
def se5(p):
    p /= 100; return 100 * math.sqrt(p * (1 - p) * sum(1 / n for n in n_mod)) / 3
res5['assumed_n_by_modality'] = n_mod
res5['se_step_pp_at_60'] = se5(60)
res5['se_joint_pp_at_20'] = se5(20)
def pair(ax_i, x, y, rho):
    sx, sy = se5(x), se5(y); se = math.sqrt(sx * sx + sy * sy - 2 * rho * sx * sy); return p2((x - y) / se)
for ax_i, ax in ((1, 'Step'), (3, 'Joint')):
    for other, oi in (('SBS', 1), ('BS', 2)):
        for rho in (0.0, 0.5):
            ps = [pair(ax_i, v[0][ax_i], v[oi][ax_i], rho) for v in M5.values()]
            hp = holm(ps)
            res5[f'AAO_vs_{other}_{ax}_rho{rho}'] = {
                'n_sig_holm05': sum(h < .05 for h in hp),
                'sig_models': [m for m, h in zip(M5, hp) if h < .05],
                'diffs': {m: round(v[0][ax_i] - v[oi][ax_i], 1) for m, v in M5.items()}}
OUT['table5'] = res5

# ---------------- 표 4 평균 대 표 5 AAO 평균 ----------------
cons = {}
for m, v in M4.items():
    if all(k in v for k in ('text', 'image', 'video')):
        j4 = [S.mean(v[mod][3] for mod in ('text', 'image', 'video')), S.mean(v[mod][1] for mod in ('text', 'image', 'video'))]
        cons[m] = {'table4_mean_joint': round(j4[0], 1), 'table5_AAO_joint': M5[m][0][3], 'table4_mean_step': round(j4[1], 1), 'table5_AAO_step': M5[m][0][1]}
OUT['table4_vs_table5_AAO'] = cons

# ---------------- 원판 Who&When 대비 (9번 폴더 README 기준 수치) ----------------
OUT['vs_original_who_and_when'] = {
    'orig_step_acc_handcrafted_gpt4o_pct': [3.5, 8.8], 'orig_always_last_step_handcrafted_pct': 12.1,
    'orig_agent_acc_all_at_once_pct_approx': 55,
    'pro_step_acc_range_pct': [min(v['text'][1] for v in M4.values()), max(v['text'][1] for v in M4.values())],
    'note': '라벨 정의(사람 판단 vs 주입), 궤적 길이(원판 손수 만든 중앙값 33단계, 알고리즘 생성 중앙값 10, Pro 평균 7.5), 모델 세대가 모두 다르므로 정확도 직접 비교는 하지 않는다.'}

json.dump(OUT, open(os.path.join(HERE, 'recompute_results.json'), 'w'), indent=1, ensure_ascii=False, default=float)
print('ok')
