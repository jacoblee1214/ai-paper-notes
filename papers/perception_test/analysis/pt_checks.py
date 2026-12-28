"""Perception Test mc-vQA 주석 집계와 통계 점검 (문항 원문은 출력에 넣지 않음).
입력: data/mc_question_{train,valid,test}_annotations/*.json (공개 주석, 정답은 train/valid만)
출력: analysis/pt_checks_results.json
실행: python3 analysis/pt_checks.py  (표준 라이브러리 + math만 사용, 1초 안팎)
"""
import json, math, collections as C, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def load(s):
    return json.load(open(f'{ROOT}/data/mc_question_{s}_annotations/mc_question_{s}.json'))
D = {s: load(s) for s in ['train', 'valid', 'test']}
R = {}

def wilson(k, n, z=1.959964):
    if n == 0: return (float('nan'),) * 2
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)

def rows(s):
    out = []
    for vid, v in D[s].items():
        for q in v['mc_question']:
            out.append(dict(vid=vid, q=q['question'], opts=tuple(q['options']), ans=q.get('answer_id'),
                            area=q.get('area'), rea=q.get('reasoning'), tag=q.get('tag', []), meta=v['metadata']))
    return out
RO = {s: rows(s) for s in D}

# A. 규모
R['A_sizes'] = {s: dict(videos=len(D[s]), questions=len(RO[s])) for s in D}
R['A_sizes']['total'] = dict(videos=sum(len(D[s]) for s in D), questions=sum(len(RO[s]) for s in D))
allq = {s: set(r['q'] for r in RO[s]) for s in D}
R['A_unique_question_text'] = {s: len(allq[s]) for s in D}
R['A_unique_question_text']['all'] = len(set().union(*allq.values()))
keys = {s: set((r['q'], frozenset(r['opts'])) for r in RO[s]) for s in D}
R['A_unique_key_question_optionset'] = {s: len(keys[s]) for s in D}
R['A_unique_key_question_optionset']['all'] = len(set().union(*keys.values()))
R['A_test_keys_seen_in_train'] = sum(k in keys['train'] for k in keys['test']) / len(keys['test'])
R['A_valid_keys_seen_in_train'] = sum(k in keys['train'] for k in keys['valid']) / len(keys['valid'])
R['A_valid_questions_with_key_in_train'] = sum((r['q'], frozenset(r['opts'])) in keys['train'] for r in RO['valid']) / len(RO['valid'])
# 메타데이터(train+valid)
meta = [v['metadata'] for s in ['train', 'valid'] for v in D[s].values()]
R['A_meta_trainvalid'] = dict(n_videos=len(meta), cup_game=sum(m.get('is_cup_game', 0) for m in meta),
    camera_moving=sum(m.get('is_camera_moving', 0) for m in meta),
    mean_len_s=sum(m['num_frames'] / m['frame_rate'] for m in meta) / len(meta))
allm = [v['metadata'] for s in D for v in D[s].values()]
R['A_meta_all_mean_len_s'] = sum(m['num_frames'] / m['frame_rate'] for m in allm) / len(allm)

# B. 영역 x 추론 표 (train+valid, 라벨 있는 부분)
AREAS = ['memory', 'abstraction', 'physics', 'semantics']; REAS = ['descriptive', 'explanatory', 'predictive', 'counterfactual']
lab = RO['train'] + RO['valid']
tab = {}
for a in AREAS:
    for r_ in REAS:
        sel = [r for r in lab if r['area'] == a and r['rea'] == r_]
        sv = [r for r in RO['valid'] if r['area'] == a and r['rea'] == r_]
        tab[f'{a}|{r_}'] = dict(q_trainvalid=len(sel), q_valid=len(sv), videos_valid=len(set(r['vid'] for r in sv)),
            unique_questions=len(set(r['q'] for r in sel)), unique_keys=len(set((r['q'], frozenset(r['opts'])) for r in sel)))
R['B_area_reason_cells'] = tab
R['B_area_totals_trainvalid'] = {a: dict(q=sum(1 for r in lab if r['area'] == a),
    q_valid=sum(1 for r in RO['valid'] if r['area'] == a),
    videos_valid=len(set(r['vid'] for r in RO['valid'] if r['area'] == a)),
    unique_q=len(set(r['q'] for r in lab if r['area'] == a))) for a in AREAS}
R['B_reason_totals_trainvalid'] = {a: dict(q=sum(1 for r in lab if r['rea'] == a),
    q_valid=sum(1 for r in RO['valid'] if r['rea'] == a),
    unique_q=len(set(r['q'] for r in lab if r['rea'] == a))) for a in REAS}
# 논문 표 3과의 대조: 논문은 시험 분할까지 포함한 전체, 우리는 라벨 있는 분할(69.7%)
PAPER_AREA = dict(memory=7256, abstraction=12737, physics=23741, semantics=24965)
PAPER_REA = dict(descriptive=31536, explanatory=4513, predictive=1278, counterfactual=733)
share = R['A_sizes']['train']['questions'] + R['A_sizes']['valid']['questions']
share /= R['A_sizes']['total']['questions']
R['B_labeled_share'] = share
R['B_reason_vs_paper'] = {a: dict(ours=R['B_reason_totals_trainvalid'][a]['q'], paper_total=PAPER_REA[a],
    ratio=R['B_reason_totals_trainvalid'][a]['q'] / PAPER_REA[a]) for a in REAS}
# 태그 기반(다중 영역) 집계
TAGAREA = {}
for t in ['change detection', 'event recall', 'sequencing', 'visual discrimination']: TAGAREA[t] = 'memory'
for t in ['action counting', 'event counting', 'feature matching', 'object counting', 'pattern breaking', 'pattern discovery']: TAGAREA[t] = 'abstraction'
for t in ['collision', 'conservation', 'containment', 'material', 'motion', 'occlusion', 'object attributes', 'object permanence', 'quantity', 'solidity', 'spatial relations', 'stability']: TAGAREA[t] = 'physics'
for t in ['action recognition', 'adversarial action', 'colour recognition', 'distractor action', 'distractor object', 'general knowledge', 'language', 'object recognition', 'part recognition', 'place recognition', 'state recognition', 'task completion']: TAGAREA[t] = 'semantics'
tagc = C.Counter(t for r in lab for t in r['tag'])
R['B_tags_not_in_fig3'] = sorted(t for t in tagc if t not in TAGAREA)
R['B_fig3_tags_absent'] = sorted(t for t in TAGAREA if t not in tagc)
tagarea = C.Counter(TAGAREA[t] for r in lab for t in r['tag'])
R['B_tagbased_area_counts_trainvalid'] = {a: dict(ours=tagarea[a], paper_total=PAPER_AREA[a], ratio=tagarea[a] / PAPER_AREA[a]) for a in AREAS}
R['B_tag_occurrences_per_question_trainvalid'] = sum(len(r['tag']) for r in lab) / len(lab)
R['B_paper_table3_area_sum_over_questions'] = sum(PAPER_AREA.values()) / 38060
R['B_area_field_vs_tag_area_agreement'] = sum(1 for r in lab if r['area'] in set(TAGAREA.get(t) for t in r['tag'])) / len(lab)
R['B_tag_counts_valid'] = dict(C.Counter(t for r in RO['valid'] for t in r['tag']).most_common())

# C. 정답 위치·텍스트 치우침
def chi2_uniform(counts):
    n = sum(counts); e = n / len(counts)
    return sum((c - e) ** 2 / e for c in counts)
pos = {}
for s in ['train', 'valid']:
    c = C.Counter(r['ans'] for r in RO[s]); cs = [c[0], c[1], c[2]]
    pos[s] = dict(counts=cs, chi2_df2=chi2_uniform(cs), p=math.exp(-chi2_uniform(cs) / 2))  # df=2 닫힌 식
R['C_answer_position'] = pos
IDK = lambda o: o.strip().lower() in ("i don't know", "i don’t know", "na", "n/a", "none of the above")
idk_correct = sum(1 for r in lab if IDK(r['opts'][r['ans']])) / len(lab)
idk_present = sum(1 for r in lab if any(IDK(o) for o in r['opts'])) / len(lab)
R['C_idk_like_option'] = dict(present_share=idk_present, correct_share=idk_correct,
    correct_share_given_present=sum(1 for r in lab if any(IDK(o) for o in r['opts']) and IDK(r['opts'][r['ans']])) / max(1, sum(1 for r in lab if any(IDK(o) for o in r['opts']))))


# 우연 수준: 정답이 될 수 없는 'I don't know'류 선택지가 있는 문항은 사실상 2지선다
pres = R['C_idk_like_option']['present_share']
R['C_effective_chance'] = dict(nominal=1 / 3, filler_adjusted=pres * 0.5 + (1 - pres) / 3)
# 표 3의 괄호 안 고유 질문 수(36, 58, 80, 82)와 비교: 태그가 속한 영역별 고유 질문
ua = C.defaultdict(set)
for r in lab:
    for t in r['tag']: ua[TAGAREA[t]].add(r['q'])
R['B_unique_questions_by_tag_area_trainvalid'] = {a: len(ua[a]) for a in AREAS}
ut = C.defaultdict(set)
for r in lab:
    for t in r['tag']: ut[TAGAREA[t]].add((r['q'], t))
R['B_unique_question_tag_pairs_by_area'] = {a: len(ut[a]) for a in AREAS}
R['B_paper_table3_unique_questions'] = dict(memory=36, abstraction=58, physics=80, semantics=82)
R['B_questions_per_video_mean'] = len(lab) / (len(D['train']) + len(D['valid']))

# D. 빈도 기준선: 키 = (질문, 선택지 집합). train 최빈 정답 텍스트 -> valid
def key(r): return (r['q'], frozenset(r['opts']))
cnt = C.defaultdict(C.Counter)
for r in RO['train']: cnt[key(r)][r['opts'][r['ans']]] += 1
def pred_train(r):
    c = cnt.get(key(r))
    if not c: return None
    return c.most_common(1)[0][0]
V = RO['valid']
corr = []; unseen = 0
for r in V:
    p = pred_train(r)
    if p is None: unseen += 1; corr.append(1 / 3)  # 못 본 키는 무작위 기대값
    else: corr.append(1.0 if p == r['opts'][r['ans']] else 0.0)
acc_train_freq = sum(corr) / len(corr)
R['D_freq_baseline_train_to_valid'] = dict(n=len(V), accuracy=acc_train_freq, unseen_key_questions=unseen,
    wilson_naive=wilson(round(acc_train_freq * len(V)), len(V)), paper_all_shot=0.551, random=1 / 3)
# 키 단위 평균 순도(검증 내부 leave-one-out): 텍스트만으로 올릴 수 있는 상한
byk = C.defaultdict(list)
for i, r in enumerate(V): byk[key(r)].append(i)
loo = [0.0] * len(V)
for k, idx in byk.items():
    c = C.Counter(V[i]['opts'][V[i]['ans']] for i in idx)
    for i in idx:
        a = V[i]['opts'][V[i]['ans']]
        if len(idx) == 1: loo[i] = 1 / 3; continue
        c2 = c.copy(); c2[a] -= 1
        top = max(c2.values()); tied = [t for t, v in c2.items() if v == top]
        loo[i] = (1 / len(tied)) if (c2[a] == top) else 0.0
R['D_freq_loo_within_valid'] = dict(accuracy=sum(loo) / len(loo), note='valid 내부 leave-one-out 최빈 정답(동률은 균등 분할)')
# train+valid 합쳐 leave-one-out
byk2 = C.defaultdict(list)
for i, r in enumerate(lab): byk2[key(r)].append(i)
loo2 = [0.0] * len(lab)
for k, idx in byk2.items():
    c = C.Counter(lab[i]['opts'][lab[i]['ans']] for i in idx)
    for i in idx:
        a = lab[i]['opts'][lab[i]['ans']]
        if len(idx) == 1: loo2[i] = 1 / 3; continue
        c2 = c.copy(); c2[a] -= 1
        top = max(c2.values()); tied = [t for t, v in c2.items() if v == top]
        loo2[i] = (1 / len(tied)) if (c2[a] == top) else 0.0
R['D_freq_loo_trainvalid'] = sum(loo2) / len(loo2)
# 정답 텍스트 순도 분포
pur = []
for k, idx in byk2.items():
    c = C.Counter(lab[i]['opts'][lab[i]['ans']] for i in idx)
    pur.append((len(idx), max(c.values()) / len(idx)))
tot = sum(n for n, _ in pur)
R['D_key_purity'] = dict(n_keys=len(pur),
    share_questions_in_keys_purity_ge_0_9=sum(n for n, p in pur if p >= 0.9) / tot,
    share_questions_in_keys_purity_ge_0_75=sum(n for n, p in pur if p >= 0.75) / tot,
    share_questions_in_keys_purity_eq_1=sum(n for n, p in pur if p == 1.0) / tot,
    share_questions_in_keys_n_ge_10=sum(n for n, p in pur if n >= 10) / tot)


# D2. 변형: (질문, 선택지 텍스트)별 '정답이었던 비율' 점수로 고르는 영상 없는 기준선 (train으로 학습, valid 평가)
pc = C.defaultdict(lambda: [0, 0])  # (q, text) -> [정답 횟수, 등장 횟수]
for r in RO['train']:
    for j, o in enumerate(r['opts']):
        e = pc[(r['q'], o)]; e[1] += 1; e[0] += (j == r['ans'])
def blind_pred(r):
    sc = []
    for o in r['opts']:
        e = pc.get((r['q'], o))
        sc.append((e[0] + 1) / (e[1] + 3) if e else 1 / 3)   # 라플라스 평활
    m = max(sc); tied = [j for j, v in enumerate(sc) if v == m]
    return tied
corr2 = []
for r in V:
    t = blind_pred(r); corr2.append((1 / len(t)) if r['ans'] in t else 0.0)
R['D2_blind_option_text_prior_train_to_valid'] = dict(accuracy=sum(corr2) / len(corr2), n=len(V),
    wilson_naive=wilson(round(sum(corr2)), len(corr2)))
# 정답 텍스트 한 가지로 답을 거의 정함: 질문별 train 최빈 정답 텍스트가 선택지에 있으면 선택
qc = C.defaultdict(C.Counter)
for r in RO['train']: qc[r['q']][r['opts'][r['ans']]] += 1
def qpred(r):
    c = qc.get(r['q'], C.Counter())
    cand = [(c[o], j) for j, o in enumerate(r['opts']) if c[o] > 0]
    if not cand: return None
    m = max(cand)[0]; return [j for v, j in cand if v == m]
corr3 = []
for r in V:
    t = qpred(r); corr3.append(1 / 3 if t is None else ((1 / len(t)) if r['ans'] in t else 0.0))
R['D3_question_level_answer_text_frequency'] = dict(accuracy=sum(corr3) / len(corr3))
# 절반 규모 train(첫 절반 영상)로 학습했을 때의 키 기준선 (few-shot 감각)

corr_key = corr; corr = corr3   # 논문 55.1을 재현하는 질문 단위 최빈 정답 텍스트 기준선으로 이후 통계를 계산
# 영역·추론별 빈도 기준선과 신뢰구간(순진 / 영상 군집 / 키 군집)
def cluster_se(vals, groups):
    n = len(vals); m = sum(vals) / n
    sums = C.defaultdict(float)
    for v, g in zip(vals, groups): sums[g] += v - m
    return math.sqrt(sum(s * s for s in sums.values())) / n
def stat(sel_idx):
    if not sel_idx: return dict(n=0)
    vals = [corr[i] for i in sel_idx]; n = len(vals); m = sum(vals) / n
    se0 = math.sqrt(m * (1 - m) / n) if 0 < m < 1 else 0.0
    sev = cluster_se(vals, [V[i]['vid'] for i in sel_idx])
    sek = cluster_se(vals, [key(V[i]) for i in sel_idx])
    seq = cluster_se(vals, [V[i]['q'] for i in sel_idx])
    nk = len(set(key(V[i]) for i in sel_idx)); nv = len(set(V[i]['vid'] for i in sel_idx))
    nq = len(set(V[i]['q'] for i in sel_idx))
    if nq < 5: seq = None   # 군집 5개 미만이면 군집 표준오차가 무의미
    return dict(n=n, acc=m, se_naive=se0, se_video=sev, se_key=sek, deff_video=(sev / se0) ** 2 if se0 else None,
        deff_key=(sek / se0) ** 2 if se0 else None, se_q=seq, deff_q=(seq / se0) ** 2 if (se0 and seq is not None) else None, halfwidth_q=(1.96 * seq if seq is not None else None), n_videos=nv, n_keys=nk, n_unique_q=nq,
        halfwidth_naive=1.96 * se0, halfwidth_key=1.96 * sek, halfwidth_video=1.96 * sev,
        n_eff_key=(m * (1 - m) / sek ** 2) if sek else None)
R['D_freq_by_area'] = {a: stat([i for i, r in enumerate(V) if r['area'] == a]) for a in AREAS}
R['D_freq_by_reason'] = {a: stat([i for i, r in enumerate(V) if r['rea'] == a]) for a in REAS}
R['D_freq_overall'] = stat(list(range(len(V))))
R['D_freq_by_cell'] = {f'{a}|{b}': stat([i for i, r in enumerate(V) if r['area'] == a and r['rea'] == b]) for a in AREAS for b in REAS}
R['D_freq_by_tag'] = {t: stat([i for i, r in enumerate(V) if t in r['tag']]) for t in sorted(TAGAREA)
                       if any(t in r['tag'] for r in V)}

# E. 모델 점수 비교 가능성 (논문 표 A6, 검증 분할 문항 수 사용)
n = len(V)
def cmp(a, b):
    se = math.sqrt(a * (1 - a) / n + b * (1 - b) / n)
    return dict(diff=a - b, se_unpaired_naive=se, z_naive=(a - b) / se)
E = {}
E['sevila0_vs_freq_allshot'] = cmp(0.462, 0.551)
E['flamingo3b8_vs_sevila0'] = cmp(0.458, 0.462)
E['flamingo3b0_vs_9b0'] = cmp(0.436, 0.405)
E['flamingo3b8_vs_9b8'] = cmp(0.458, 0.444)
E['flamingo3b8_vs_80b8'] = cmp(0.458, 0.454)
E['sevila_ft_vs_freq'] = cmp(0.620, 0.551)
dk = R['D_freq_overall']['deff_q']; dv = R['D_freq_overall']['deff_video']
E['deff_question_cluster_from_freq_baseline'] = dk; E['deff_video_from_freq_baseline'] = dv
for k in list(E):
    if isinstance(E[k], dict) and 'z_naive' in E[k]:
        E[k]['z_question_cluster_if_same_deff'] = E[k]['z_naive'] / math.sqrt(dk)
        E[k]['z_video_cluster_if_same_deff'] = E[k]['z_naive'] / math.sqrt(dv)
R['E_model_gaps'] = E
# 최소 검출 차이 (공동 SE로 단일 모델 대 고정 목표, 키 군집)
R['E_minimal_detectable_halfwidth_by_area'] = {a: dict(naive=R['D_freq_by_area'][a]['halfwidth_naive'],
    question_cluster=R['D_freq_by_area'][a]['halfwidth_q']) for a in AREAS}

# F. 사람 기준선 (논문 §5, 부록)
F = {}
F['answers'] = 126 * 10
F['participants_x_questions'] = 30 * 42
F['acc'] = 0.914
k_ans = round(0.914 * 1260)
F['wilson_n1260_naive'] = wilson(k_ans, 1260)
F['wilson_n126_question_level'] = wilson(round(0.914 * 126), 126)
F['expected_questions_per_reason_if_proportional_valid'] = {a: 126 * R['B_reason_totals_trainvalid'][a]['q'] / len(lab) for a in REAS}
F['expected_questions_per_area_if_proportional'] = {a: 126 * R['B_area_totals_trainvalid'][a]['q'] / len(lab) for a in AREAS}
F['unique_question_cap_per_reason_paper_table3'] = {'descriptive': 106, 'explanatory': 14, 'predictive': 7, 'counterfactual': 5}
F['wilson_for_cell_of_5_questions_all_correct'] = wilson(5, 5)
F['wilson_for_cell_of_2_questions_acc_914'] = wilson(round(0.914 * 2 * 10), 20)
F['wilson_for_cell_n7_questions'] = wilson(round(0.914 * 7), 7)
# 사람 91.4 대 빈도 55.1, 모델 46.2
F['gap_human_vs_sevila'] = 0.914 - 0.462; F['gap_human_vs_freq'] = 0.914 - 0.551
F['human_headroom_over_freq_closed_by_sevila_ft'] = (0.620 - 0.551) / (0.914 - 0.551)
R['F_human'] = F
# 질문 수준 부트스트랩 대신 닫힌 식: 군집 표본 오차 범위(ICC 가정별)
icc = {}
for rho in [0.0, 0.1, 0.3, 0.5]:
    deff = 1 + (10 - 1) * rho  # 문항당 10명 평가, 평균 군집 크기 10
    neff = 1260 / deff
    icc[str(rho)] = dict(deff=deff, n_eff=neff, wilson=wilson(0.914 * neff, neff))
R['F_human_icc_scenarios'] = icc


# G. 공식 노트북(baselines/mc_vqa.ipynb, 커밋 3938d2f)에 하드코딩된 사람·Flamingo 영역/추론별 값으로 역산
NB_HUMAN_AREA = dict(memory=0.9181818181818181, abstraction=0.9017241379310343, physics=0.9, semantics=0.9499999999999997)
NB_HUMAN_REA = dict(descriptive=0.9232323232323233, explanatory=0.9, predictive=0.7571428571428572, counterfactual=1.0)
NB_FLAM_AREA = dict(memory=0.38321870701513067, abstraction=0.4105691056910569, physics=0.4334004361684281, semantics=0.5011517991897688)
NB_FLAM_REA = dict(descriptive=0.47036196241644596, explanatory=0.4326334208223972, predictive=0.36932707355242567, counterfactual=0.22128851540616246)
G = {}
# 사람: 질문 수 q_i에 10명씩 -> 정답 수 = acc*10*q_i 가 정수가 되는 q_i. 알려진 제약: 합 126, 전체 정답 1152(=0.914*1260 반올림)
G['human_reason_q_inferred'] = dict(descriptive=99, explanatory=15, predictive=7, counterfactual=5)
G['human_area_q_inferred'] = dict(memory=11, abstraction=58, physics=27, semantics=30)
for name, qs, acc in (('reason', G['human_reason_q_inferred'], NB_HUMAN_REA), ('area', G['human_area_q_inferred'], NB_HUMAN_AREA)):
    corr_n = {k: acc[k] * 10 * qs[k] for k in qs}
    G[f'human_{name}_correct_answers'] = corr_n
    G[f'human_{name}_total_acc'] = sum(corr_n.values()) / 1260
    G[f'human_{name}_total_questions'] = sum(qs.values())
    G[f'human_{name}_wilson_naive'] = {k: wilson(round(corr_n[k]), qs[k] * 10) for k in qs}
    G[f'human_{name}_wilson_question_level'] = {k: wilson(round(corr_n[k] / 10), qs[k]) for k in qs}
# 벤치마크 구성 비율로 다시 가중한 사람 정확도
tot = len(lab)
wa = {a: R['B_area_totals_trainvalid'][a]['q'] / tot for a in AREAS}
wr = {a: R['B_reason_totals_trainvalid'][a]['q'] / tot for a in REAS}
G['human_reweighted_by_area'] = sum(wa[a] * NB_HUMAN_AREA[a] for a in AREAS)
G['human_reweighted_by_reason'] = sum(wr[a] * NB_HUMAN_REA[a] for a in REAS)
G['human_sample_share_vs_benchmark_share_area'] = {a: dict(sample=G['human_area_q_inferred'][a] / 126, benchmark=wa[a]) for a in AREAS}
G['human_sample_share_vs_benchmark_share_reason'] = {a: dict(sample=G['human_reason_q_inferred'][a] / 126, benchmark=wr[a]) for a in REAS}
# Flamingo(노트북 'Flamingo' 행) 가중 합 -> 논문 표 A6의 8-shot Flamingo-3B 45.8과 대조
G['flamingo_reweighted_by_reason'] = sum(wr[a] * NB_FLAM_REA[a] for a in REAS)
G['flamingo_reweighted_by_area'] = sum(wa[a] * NB_FLAM_AREA[a] for a in AREAS)
G['flamingo_vs_allshot_freq_by_area'] = {a: dict(flamingo=NB_FLAM_AREA[a], freq=R['D_freq_by_area'][a]['acc']) for a in AREAS}
G['flamingo_vs_allshot_freq_by_reason'] = {a: dict(flamingo=NB_FLAM_REA[a], freq=R['D_freq_by_reason'][a]['acc']) for a in REAS}
nf = R['D_freq_by_reason']['counterfactual']['n']
G['flamingo_counterfactual_wilson_naive'] = wilson(round(NB_FLAM_REA['counterfactual'] * nf), nf)
G['hardcoded_in_notebook'] = 'baselines/mc_vqa.ipynb 의 Radar Plot 셀'
R['G_notebook_values'] = G

json.dump(R, open(f'{ROOT}/analysis/pt_checks_results.json', 'w'), indent=1, ensure_ascii=False, default=lambda o: list(o))
print('ok')
