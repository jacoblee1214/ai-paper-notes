"""공개 릴리스(HF Leoxx/whowhen_pro)의 text·video 분할로 구성 통계, 내부 일관성, 단순 기준선을 계산한다.

입력(저장소 루트 기준, gitignore된 data/ 아래):
  data/text.parquet   HF 변환 parquet(23 MB), data/video.jsonl (21 MB)
  analysis/hf_split_counts.json  datasets-server 통계 (image 6.8 GB, image_gui 11 GB는 받지 않고 개수만)
모델 추론이나 API 호출은 없다. 결과는 release_stats_results.json.
실행: OMP_NUM_THREADS=1 python3 -I analysis/release_stats.py  (논문 폴더에서)
"""
import json, collections as C, statistics as S, os, sys
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = {}

# ---------- 0. 개수 대조 ----------
counts = json.load(open(os.path.join(HERE, 'hf_split_counts.json')))
rel_total = sum(v['num_examples'] for v in counts.values())
paper_total = 12326
mod_n = {'text': counts['text']['num_examples'],
         'image(+gui)': counts['image']['num_examples'] + counts['image_gui']['num_examples'],
         'video': counts['video']['num_examples']}
paper_share = {'text': 0.51, 'image': 0.42, 'video': 0.07}   # 그림 3
bench = set()
fws = set()
for v in counts.values():
    bench |= set(v['benchmark']); fws |= set(v['framework'])
# 논문 표 7의 분류(MathChat은 다중 에이전트, DVD는 단일)로 센 다중 에이전트 프레임워크
multi_fw = {'debate', 'dylan', 'macnet', 'magentic-one', 'metagpt', 'mathchat', 'coact'}
n_multi = sum(n for v in counts.values() for f, n in v['framework'].items() if f in multi_fw)
OUT['counts'] = {
    'release_total': rel_total, 'paper_total': paper_total,
    'missing': paper_total - rel_total, 'missing_share': (paper_total - rel_total) / paper_total,
    'release_by_modality': mod_n,
    'release_share': {k: v / rel_total for k, v in mod_n.items()},
    'implied_paper_n_from_fig3': {k: round(v * paper_total) for k, v in paper_share.items()},
    'implied_missing_by_modality': {
        'text': round(.51 * paper_total) - mod_n['text'],
        'image': round(.42 * paper_total) - mod_n['image(+gui)'],
        'video': round(.07 * paper_total) - mod_n['video']},
    'n_benchmarks_in_release': len(bench), 'benchmarks': sorted(bench),
    'n_frameworks_in_release': len(fws), 'frameworks': sorted(fws),
    'multi_agent_share_release': n_multi / rel_total,
    'multi_agent_share_if_all_missing_single': n_multi / paper_total,
}

# ---------- 1. 데이터 읽기 ----------
def load_text():
    t = pq.read_table(os.path.join(ROOT, 'data/text.parquet'),
                      columns=['id', 'framework', 'benchmark', 'ground_truth', 'trajectory', 'extras', 'task']).to_pylist()
    return t

def load_video():
    return [json.loads(l) for l in open(os.path.join(ROOT, 'data/video.jsonl'))]

text = load_text(); video = load_video()
for r in text: r['modality'] = 'text'
for r in video: r['modality'] = 'video'
ALL = text + video
for r in ALL:
    r['gt'] = json.loads(r['ground_truth']); r['tr'] = json.loads(r['trajectory']); r['ex'] = json.loads(r['extras'] or '{}')

def words(tr):
    n = 0
    def walk(x):
        nonlocal n
        if isinstance(x, str): n += len(x.split())
        elif isinstance(x, dict):
            for v in x.values(): walk(v)
        elif isinstance(x, list):
            for v in x: walk(v)
    walk(tr); return n

# ---------- 2. 정규화된 라벨 좌표 (score.py와 같은 매핑) ----------
def step_coord(r):
    g, fw = r['gt'], r['framework']
    if fw == 'mathchat': return str(2 * int(g['round']) + int(g['position']))
    if fw == 'metagpt': return str(int(g['stage']))
    if fw == 'dvd': return str(int(g['step']) - 2)
    if fw == 'eva': return str((int(g['step']) - 2) // 2)
    if fw in ('debate', 'dylan'): return str(g['round'])
    if fw == 'macnet': return f"{g['round']}.{g['position']}"
    return str(g['step'])

def agents(r):
    g, fw = r['gt'], r['framework']
    if fw in ('debate', 'dylan'): return set(g['agents'])
    if g.get('agent') is None: return {'agent'}
    return {g['agent']}

MULTI_TEXT = ['debate', 'dylan', 'macnet', 'magentic-one', 'metagpt']
MULTI_VIDEO = ['dvd']
SINGLE = {'smolagents', 'alfagent', 'mathchat', 'eva'}

by = C.defaultdict(list)
for r in ALL: by[r['framework']].append(r)

# ---------- 3. 프레임워크별 기술 통계 ----------
fwstats = {}
for fw, R in by.items():
    n = len(R)
    modes = C.Counter(r['gt']['mode'] for r in R)
    steps = C.Counter(step_coord(r) for r in R)
    ag = C.Counter()
    for r in R:
        for a in agents(r): ag[a] += 1
    best_agent, best_cov = ag.most_common(1)[0]
    fwstats[fw] = {
        'n': n, 'modality': R[0]['modality'],
        'n_messages_mean': S.mean(len(r['tr']) for r in R),
        'words_mean': S.mean(words(r['tr']) for r in R),
        'agent_majority': best_agent, 'agent_majority_share': best_cov / n,
        'step_modal': steps.most_common(1)[0][0], 'step_modal_share': steps.most_common(1)[0][1] / n,
        'n_step_values': len(steps),
        'mode_counts': dict(modes.most_common()),
        'mode_majority_share': modes.most_common(1)[0][1] / n,
    }
OUT['framework_stats'] = fwstats

# 평균 단어 수(논문 표 2: 1,139, 이미지 포함 전체). text+video만
OUT['trace_stats_text_video'] = {
    'n': len(ALL),
    'words_mean_text': S.mean(words(r['tr']) for r in text),
    'words_mean_video': S.mean(words(r['tr']) for r in video),
    'messages_mean_text': S.mean(len(r['tr']) for r in text),
    'messages_mean_video': S.mean(len(r['tr']) for r in video),
    'paper_table2': {'avg_steps': 7.5, 'max_steps': 50, 'avg_words_trace': 1139},
}

# ---------- 4. 모드 분포 ----------
modes_all = C.Counter(r['gt']['mode'] for r in ALL)
OUT['modes_text_video'] = {'n_distinct': len(modes_all), 'counts': dict(modes_all.most_common())}
# 위치에 따라 모드가 결정되는 구조: debate 라운드 1, macnet node_1
def share(fw, cond):
    R = by[fw]; return sum(cond(r) for r in R) / len(R)
OUT['mode_position_coupling'] = {
    'debate_round1_is_C3': sum(1 for r in by['debate'] if r['gt']['round'] == 1 and r['gt']['mode'] == 'C.3') / max(1, sum(1 for r in by['debate'] if r['gt']['round'] == 1)),
    'debate_round0_is_C3': sum(1 for r in by['debate'] if r['gt']['round'] == 0 and r['gt']['mode'] == 'C.3'),
    'macnet_round1_is_C3': sum(1 for r in by['macnet'] if r['gt']['round'] == 1 and r['gt']['mode'] == 'C.3') / sum(1 for r in by['macnet'] if r['gt']['round'] == 1),
    'macnet_round0_is_C3': sum(1 for r in by['macnet'] if r['gt']['round'] == 0 and r['gt']['mode'] == 'C.3'),
    'macnet_with_accepted_alternates': sum(1 for r in by['macnet'] if r['gt'].get('accepted_predictions')),
    'n_C3_text_video': modes_all.get('C.3', 0),
    'metagpt_stage_vs_mode': {f"{k}": dict(C.Counter(r['gt']['mode'] for r in by['metagpt'] if r['gt']['stage'] == k)) for k in (0, 1)},
}
# EVA: 모드와 위치 / 마지막 단계의 결합
eva = by['eva']
OUT['eva_mode_vs_step'] = {m: dict(C.Counter(step_coord(r) for r in eva if r['gt']['mode'] == m)) for m in sorted({r['gt']['mode'] for r in eva})}
dvd = by['dvd']
OUT['dvd_mode_vs_agent'] = {m: dict(C.Counter(r['gt']['agent'] for r in dvd if r['gt']['mode'] == m)) for m in sorted({r['gt']['mode'] for r in dvd})}

# ---------- 5. 내부 일관성 ----------
cons = {}
# video: 주입 표지와 정답 단계, 최종 답과 참조 정답
vd = {'n': len(video), 'one_injected_flag': 0, 'flag_equals_gt_step': 0, 'final_answer_differs_from_reference': 0}
for r in video:
    idx = [i for i, m in enumerate(r['tr']) if str(m.get('injected')) == 'True']
    vd['one_injected_flag'] += len(idx) == 1
    vd['flag_equals_gt_step'] += idx == [r['gt']['step']]
    task = json.loads(r['task'])
    vd['final_answer_differs_from_reference'] += str(r['ex'].get('final_answer')).strip().upper() != str(task.get('answer')).strip().upper()
cons['video'] = vd
# macnet/metagpt/mathchat: is_injected 플래그 1개, GT와 일치, 앞부분 전부 replayed
for fw in ('macnet', 'metagpt', 'mathchat'):
    d = {'n': len(by[fw]), 'one_injected': 0, 'gt_agent_matches': 0, 'prefix_all_replayed': 0, 'post_injection_msgs_mean': []}
    for r in by[fw]:
        tr = [m for m in r['tr'] if m.get('kind') != 'user' and m.get('kind') != 'final_answer']
        inj = [i for i, m in enumerate(tr) if str(m.get('is_injected')).lower() == 'true']
        if len(inj) == 1:
            d['one_injected'] += 1
            m = tr[inj[0]]
            d['gt_agent_matches'] += (m.get('agent_id') == r['gt']['agent'] or m.get('role') == r['gt']['agent'])
            d['prefix_all_replayed'] += all(str(x.get('is_replayed')).lower() == 'true' for x in tr[:inj[0]])
            d['post_injection_msgs_mean'].append(len(tr) - inj[0] - 1)
    d['post_injection_msgs_mean'] = S.mean(d['post_injection_msgs_mean'])
    cons[fw] = d
# magentic-one: phase 표지
d = {'n': len(by['magentic-one']), 'one_injected_phase': 0, 'gt_step_matches': 0, 'gt_agent_matches': 0, 'prefix_all_replayed': 0, 'live_after': 0}
for r in by['magentic-one']:
    tr = [m for m in r['tr'] if m.get('kind') == 'agent']
    ph = lambda m: str(m.get('phase'))
    inj = [i for i, m in enumerate(tr) if 'injected' in ph(m)]
    if len(inj) == 1:
        d['one_injected_phase'] += 1
        m = tr[inj[0]]
        d['gt_step_matches'] += (f"{m['round']}.{m['position']}" == str(r['gt']['step']))
        d['gt_agent_matches'] += (m['agent'] == r['gt']['agent'])
        d['prefix_all_replayed'] += all('replayed' in ph(x) for x in tr[:inj[0]])
        d['live_after'] += all('live' in ph(x) for x in tr[inj[0] + 1:])
cons['magentic-one'] = d
# macnet/metagpt 채점 결과 분포(실패 판정이 코드 평가에서 나왔는지)
cons['eval_status'] = {fw: dict(C.Counter(str(r['ex'].get('eval_status')) for r in by[fw])) for fw in ('macnet', 'metagpt')}
# smolagents/alfagent: GT 단계가 마지막 단계인 비율
for fw in ('smolagents', 'alfagent'):
    last = 0; pos = []
    for r in by[fw]:
        sn = [int(m['step_number']) for m in r['tr'] if m.get('kind') == 'action']
        last += r['gt']['step'] == max(sn); pos.append(r['gt']['step'] / max(sn))
    cons[fw] = {'gt_is_last_action_step': last / len(by[fw]), 'rel_pos_mean': S.mean(pos),
                'share_pos_40_80pct': sum(.4 <= p <= .8 for p in pos) / len(pos)}
OUT['consistency'] = cons

# ---------- 6. 기준선 (제출된 라벨에 대한 표본 내 단순 규칙) ----------
def macro_f1(preds, golds):
    labels = sorted(set(golds) | set(preds)); f1s = []
    for lab in labels:
        tp = sum(p == lab and g == lab for p, g in zip(preds, golds))
        fp = sum(p == lab and g != lab for p, g in zip(preds, golds))
        fn = sum(p != lab and g == lab for p, g in zip(preds, golds))
        pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        if tp + fn > 0: f1s.append(f1)
    return S.mean(f1s) if f1s else 0.0

def modality_baselines(rows, multi):
    fwl = sorted({r['framework'] for r in rows})
    who = {fw: fwstats[fw]['agent_majority_share'] for fw in fwl if fw in multi}
    when_modal = {fw: fwstats[fw]['step_modal_share'] for fw in fwl}
    # 마지막 단계 규칙
    preds, golds = [], []
    for fw in fwl:
        maj = C.Counter(r['gt']['mode'] for r in by[fw]).most_common(1)[0][0]
        for r in by[fw]: preds.append(maj); golds.append(r['gt']['mode'])
    f1_fw = macro_f1(preds, golds)
    gm = C.Counter(r['gt']['mode'] for r in rows).most_common(1)[0][0]
    f1_glob = macro_f1([gm] * len(rows), [r['gt']['mode'] for r in rows])
    return {'who_majority_by_fw': who, 'who_macro': S.mean(who.values()) if who else None,
            'when_modal_by_fw': when_modal, 'when_modal_macro': S.mean(when_modal.values()),
            'what_fw_majority_macroF1': f1_fw, 'what_global_majority_macroF1': f1_glob}

OUT['baselines'] = {'text': modality_baselines(text, set(MULTI_TEXT)),
                    'video': modality_baselines(video, set(MULTI_VIDEO))}
# 비디오 마지막 단계 규칙
last = {}
for fw in ('dvd', 'eva'):
    R = by[fw]; k = 0; ch = 0
    for r in R:
        n_msg = len(r['tr'])
        nrend = n_msg - 2 if fw == 'dvd' else (n_msg - 2 + 1) // 2
        rend = int(step_coord(r)); k += rend == nrend - 1; ch += 1 / nrend
    last[fw] = {'n': len(R), 'gt_is_last_rendered_step': k / len(R), 'uniform_chance': ch / len(R)}
last['macro_over_dvd_eva'] = S.mean(v['gt_is_last_rendered_step'] for v in last.values())
last['pooled'] = (last['dvd']['gt_is_last_rendered_step'] * 168 + last['eva']['gt_is_last_rendered_step'] * 748) / 916
OUT['video_last_step_rule'] = last


# ---------- 7. 주입 위치 (논문 부록 E.4: 40-80% 구간 64%) ----------
# 평평한 단계 번호가 있는 네 프레임워크만: 상대 위치 = 라벨 단계 / 마지막 단계 (0 = 첫 단계, 1 = 마지막)
posrows = {}
for fw in ('smolagents', 'alfagent', 'dvd', 'eva'):
    ps = []
    for r in by[fw]:
        if fw in ('smolagents', 'alfagent'):
            sn = [int(m['step_number']) for m in r['tr'] if m.get('kind') == 'action']
            lo, hi = min(sn), max(sn); ps.append((r['gt']['step'] - lo) / (hi - lo) if hi > lo else 1.0)
        else:
            n_msg = len(r['tr']); nrend = n_msg - 2 if fw == 'dvd' else (n_msg - 2 + 1) // 2
            rend = int(step_coord(r)); ps.append(rend / (nrend - 1) if nrend > 1 else 1.0)
    posrows[fw] = ps
allp = [p for v in posrows.values() for p in v]
OUT['injection_position'] = {
    'frameworks': list(posrows), 'n': len(allp),
    'share_40_80': sum(.4 <= p <= .8 for p in allp) / len(allp),
    'share_at_last_step': sum(p >= 0.9999 for p in allp) / len(allp),
    'share_at_first_step': sum(p <= 0.0001 for p in allp) / len(allp),
    'by_framework': {fw: {'share_40_80': sum(.4 <= p <= .8 for p in v) / len(v), 'share_last': sum(p >= 0.9999 for p in v) / len(v), 'share_first': sum(p <= 0.0001 for p in v) / len(v)} for fw, v in posrows.items()},
    'paper_E4_share_40_80': 0.64,
}

json.dump(OUT, open(os.path.join(HERE, 'release_stats_results.json'), 'w'), indent=1, ensure_ascii=False, default=float)
print('ok', rel_total, OUT['counts']['missing'])
