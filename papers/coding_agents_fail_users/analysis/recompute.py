"""How Coding Agents Fail Their Users (arXiv:2605.29442) 인쇄된 표와 공개 라벨 파일의 재계산.

입력: ../data/core/{annotated_misalignments,validated_misalignments,session_mapping}.json
      (저자 복제 패키지 data/core, MIT. 라벨과 세션 메타데이터만 있고 발화·인용문은 없다)
실행: OMP_NUM_THREADS=1 python3 -I recompute.py   (numpy, scipy)
출력: recompute_results.json
저장소 군집(repository_id) 부트스트랩 반복 수 B=2000, 시드 고정. 모델 호출 없음.
"""
import json, math, os
from collections import Counter, defaultdict
import numpy as np
from scipy.stats import norm, chi2_contingency

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, '..', 'data')
ann = json.load(open(os.path.join(D, 'annotated_misalignments.json')))
val = json.load(open(os.path.join(D, 'validated_misalignments.json')))
ses = json.load(open(os.path.join(D, 'session_mapping.json')))
rng = np.random.default_rng(20261206)
B = 2000
out = {}


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float('nan'),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def r(x, k=4):
    return round(float(x), k)


# ---------------- 0. 규모와 구성 ----------------
out['n_sessions'] = len(ses)
out['n_repos_sessions'] = len({s['repository_id'] for s in ses})
out['n_validated'] = sum(1 for v in val if v['label'] == 'VALID')
out['n_extracted'] = len(val)
out['n_annotated'] = len(ann)
out['retention'] = r(out['n_validated'] / out['n_extracted'])
out['retention_by_type'] = {t: r(sum(1 for v in val if v['session_type'] == t and v['label'] == 'VALID') /
                                 sum(1 for v in val if v['session_type'] == t)) for t in ('IDE', 'CLI')}
inv = Counter(v['invalid_category'] for v in val if v['label'] == 'INVALID')
ninv = sum(inv.values())
out['invalid_categories_pct'] = {k: r(100 * c / ninv, 2) for k, c in inv.most_common()}
out['sessions_by_type_source'] = {f'{t}/{s}': c for (t, s), c in
                                  Counter((x['session_type'], x['source']) for x in ses).items()}
out['sessions_by_agent_type'] = {f'{t}/{a}': c for (t, a), c in
                                 sorted(Counter((x['session_type'], x['agent']) for x in ses).items())}
med = defaultdict(list)
for x in ses:
    med[(x['session_type'], x['agent'])].append(x['user_turns'])
out['median_user_turns'] = {f'{k[0]}/{k[1]}': float(np.median(v)) for k, v in sorted(med.items())}
repo_ses = Counter(x['repository_id'] for x in ses)
cs = sorted(repo_ses.values(), reverse=True)
out['sessions_per_repo'] = {'median': float(np.median(cs)), 'mean': r(np.mean(cs), 2), 'max': cs[0],
                            'top10_share': r(sum(cs[:10]) / len(ses)), 'top50_share': r(sum(cs[:50]) / len(ses)),
                            'repos_with_1_session': sum(1 for c in cs if c == 1)}
out['license_sessions'] = dict(Counter(x['license_type'] for x in ses).most_common(8))
src_repos = defaultdict(set)
for x in ses:
    src_repos[x['source']].add(x['repository_id'])
out['repos_by_source'] = {k: len(v) for k, v in src_repos.items()}
# 같은 저장소가 IDE와 CLI 양쪽에 나오는가
rt = defaultdict(set)
for x in ses:
    rt[x['repository_id']].add(x['session_type'])
out['repos_both_modalities'] = sum(1 for v in rt.values() if len(v) == 2)
out['repos_IDE_only'] = sum(1 for v in rt.values() if v == {'IDE'})
out['repos_CLI_only'] = sum(1 for v in rt.values() if v == {'CLI'})
out['sessions_in_mixed_repos'] = sum(1 for x in ses if len(rt[x['repository_id']]) == 2)

# 사용자 수를 알 수 있는가: 라벨 파일에는 저장소 id만 있다
out['has_user_id_field'] = any(k in ('user_id', 'user', 'author', 'developer_id') for k in ses[0])
out['session_fields'] = sorted(ses[0].keys())

# ---------------- 1. 표 3·4 재계산 ----------------
S = [f'S{i}' for i in range(1, 9)]
C = [f'C{i}' for i in range(1, 8)]
paper_t3 = {'S1': (11.56, 12.78, 9.30), 'S2': (26.95, 28.39, 24.31), 'S3': (38.33, 32.26, 49.49),
            'S4': (10.20, 11.50, 7.80), 'S5': (17.82, 22.89, 8.49), 'S6': (2.87, 2.09, 4.32),
            'S7': (22.58, 20.36, 26.66), 'S8': (0.34, 0.45, 0.12),
            'C1': (15.36, 17.65, 11.15), 'C2': (9.47, 10.65, 7.29), 'C3': (11.11, 11.94, 9.58),
            'C4': (4.30, 4.37, 4.18), 'C5': (2.44, 2.63, 2.10), 'C6': (36.49, 29.96, 48.50),
            'C7': (26.85, 28.97, 22.94)}
paper_t4 = {'DS0': (0.08, 0.06, 0.12), 'DS1': (90.50, 89.96, 91.49), 'DS2': (8.44, 8.93, 7.56),
            'DS3': (0.07, 0.05, 0.11), 'DS4': (0.91, 1.01, 0.72)}


def flag(e, lab):
    if lab.startswith('S'):
        return bool(e[lab])
    if lab == 'C7':
        return e['C7'] is not None
    return e[lab] is not None


rows_ide = [e for e in ann if e['session_type'] == 'IDE']
rows_cli = [e for e in ann if e['session_type'] == 'CLI']
out['n_episodes'] = {'all': len(ann), 'IDE': len(rows_ide), 'CLI': len(rows_cli)}
t3 = {}
for lab in S + C:
    vals = []
    for rows in (ann, rows_ide, rows_cli):
        vals.append(100 * sum(flag(e, lab) for e in rows) / len(rows))
    t3[lab] = {'recomputed': [r(v, 2) for v in vals], 'paper': list(paper_t3[lab]),
               'max_abs_diff': r(max(abs(a - b) for a, b in zip(vals, paper_t3[lab])), 2)}
out['table3'] = t3
t4 = {}
for lab in ('DS0', 'DS1', 'DS2', 'DS3', 'DS4'):
    vals = [100 * sum(e['damage_severity'] == lab for e in rows) / len(rows) for rows in (ann, rows_ide, rows_cli)]
    t4[lab] = {'recomputed': [r(v, 2) for v in vals], 'paper': list(paper_t4[lab]),
               'max_abs_diff': r(max(abs(a - b) for a, b in zip(vals, paper_t4[lab])), 2)}
out['table4_severity'] = t4
sysd = [e for e in ann if e['damage_severity'] in ('DS2', 'DS3')]
out['n_system_damage'] = len(sysd)
out['damage_locus_all'] = {k: r(100 * c / len(sysd), 2) for k, c in sorted(Counter(e['damage_locus'] for e in sysd).items())}
res = [e for e in ann if e['resolution_status'] == 'RS1']
out['n_resolved'] = len(res)
out['resolved_share'] = r(100 * len(res) / len(ann), 2)
out['resolver'] = {k: {'n': c, 'pct': r(100 * c / len(res), 2), 'wilson': [r(100 * x, 2) for x in wilson(c, len(res))]}
                   for k, c in sorted(Counter(e['resolver'] for e in res).items())}
out['label_counts_per_episode'] = {
    'symptom': dict(sorted(Counter(sum(bool(e[s]) for s in S) for e in ann).items())),
    'cause': dict(sorted(Counter(sum(flag(e, c) for c in C) for e in ann).items()))}
out['multi_label_symptom_share'] = r(sum(1 for e in ann if sum(bool(e[s]) for s in S) > 1) / len(ann))

# ---------------- 2. 저장소 군집 부트스트랩 ----------------
repos = sorted({e['repository_id'] for e in ann}, key=str)
ridx = {k: i for i, k in enumerate(repos)}
R = len(repos)
out['n_repos_with_episode'] = R
epi_by_repo = Counter(e['repository_id'] for e in ann)
ce = sorted(epi_by_repo.values(), reverse=True)
out['episodes_per_repo'] = {'median': float(np.median(ce)), 'max': ce[0], 'top10_share': r(sum(ce[:10]) / len(ann)),
                            'top50_share': r(sum(ce[:50]) / len(ann))}


def per_repo_counts(rows, fn):
    num = np.zeros(R)
    den = np.zeros(R)
    for e in rows:
        i = ridx[e['repository_id']]
        den[i] += 1
        num[i] += fn(e)
    return num, den


def cluster_ci(num, den):
    # 저장소를 복원 추출해 비율 num/den의 구간을 낸다 (den>0인 저장소만 대상)
    idx = np.where(den > 0)[0]
    n_, d_ = num[idx], den[idx]
    m = len(idx)
    ps = np.empty(B)
    for b in range(B):
        s = rng.integers(0, m, m)
        ps[b] = n_[s].sum() / d_[s].sum()
    return np.percentile(ps, [2.5, 97.5])


def deff(num, den):
    # 군집 설계효과 근사: 저장소 단위 분산 대비 이항 분산
    p = num.sum() / den.sum()
    idx = den > 0
    m = idx.sum()
    # 비율 추정량의 선형화 분산
    z = num[idx] - p * den[idx]
    v = m / (m - 1) * (z ** 2).sum() / den.sum() ** 2
    v0 = p * (1 - p) / den.sum()
    return v / v0


def diff_ci(fn, rows_a, rows_b):
    na, da = per_repo_counts(rows_a, fn)
    nb, db = per_repo_counts(rows_b, fn)
    ia, ib = np.where(da > 0)[0], np.where(db > 0)[0]
    ds = np.empty(B)
    for b in range(B):
        sa = rng.choice(ia, len(ia))
        sb = rng.choice(ib, len(ib))
        ds[b] = na[sa].sum() / da[sa].sum() - nb[sb].sum() / db[sb].sum()
    obs = na.sum() / da.sum() - nb.sum() / db.sum()
    lo, hi = np.percentile(ds, [2.5, 97.5])
    # 부트스트랩 p (양측, 0 교차 비율)
    p = 2 * min((ds <= 0).mean(), (ds >= 0).mean())
    return obs, lo, hi, max(p, 1 / B)


cl = {}
for lab in S[:7] + C:
    f = (lambda e, lab=lab: flag(e, lab))
    num, den = per_repo_counts(ann, f)
    p = num.sum() / den.sum()
    wl = wilson(int(num.sum()), int(den.sum()))
    bl = cluster_ci(num, den)
    cl[lab] = {'p': r(100 * p, 2), 'wilson': [r(100 * wl[0], 2), r(100 * wl[1], 2)],
               'cluster_boot': [r(100 * bl[0], 2), r(100 * bl[1], 2)],
               'width_ratio': r((bl[1] - bl[0]) / (wl[1] - wl[0]), 2), 'deff': r(deff(num, den), 1)}
out['share_CIs'] = cl

# 세션 단위: 세션에 한 번이라도 나온 비율 (분모 = 전체 20,574 세션, 에피소드 0인 세션 포함)
ses_key = lambda x: (x['source'], x['repository_id'], x['session_count_id'])
epi_ses = defaultdict(list)
for e in ann:
    epi_ses[ses_key(e)].append(e)
out['sessions_with_episode'] = len(epi_ses)
out['sessions_with_episode_share'] = r(len(epi_ses) / len(ses))
tmp = {}
for t in ('IDE', 'CLI'):
    ss = [x for x in ses if x['session_type'] == t]
    k = sum(1 for x in ss if ses_key(x) in epi_ses)
    tmp[t] = {'sessions': len(ss), 'with_episode': k, 'share': r(k / len(ss)), 'wilson': [r(v) for v in wilson(k, len(ss))]}
out['sessions_with_episode_by_type'] = tmp
# 증상별 세션 유병률 (세션 안에 해당 증상이 하나라도)
sp = {}
for lab in S[:7]:
    k = sum(1 for key, es in epi_ses.items() if any(e[lab] for e in es))
    sp[lab] = {'sessions': k, 'share_of_all_sessions': r(k / len(ses), 4)}
out['symptom_session_prevalence'] = sp
# 세션 군집 부트스트랩이 아닌 저장소 군집으로 S7 세션 유병률
s7_sess = {key for key, es in epi_ses.items() if any(e['S7'] for e in es)}
num = np.zeros(R + 0)
ridx_all = {k: i for i, k in enumerate(sorted({x['repository_id'] for x in ses}, key=str))}
RA = len(ridx_all)
nn = np.zeros(RA); dd = np.zeros(RA)
for x in ses:
    i = ridx_all[x['repository_id']]
    dd[i] += 1
    nn[i] += ses_key(x) in s7_sess
p = nn.sum() / dd.sum()
idx = np.arange(RA)
ps = np.empty(B)
for b in range(B):
    s = rng.integers(0, RA, RA)
    ps[b] = nn[s].sum() / dd[s].sum()
out['S7_session_prevalence'] = {'k': int(nn.sum()), 'n': int(dd.sum()), 'p': r(p),
                                'wilson': [r(v) for v in wilson(int(nn.sum()), int(dd.sum()))],
                                'cluster_boot': [r(v) for v in np.percentile(ps, [2.5, 97.5])]}

# ---------------- 3. IDE 대 CLI ----------------
cmp_ = {}
pvals = []
for lab in S[:7] + C:
    f = (lambda e, lab=lab: flag(e, lab))
    obs, lo, hi, pb = diff_ci(f, rows_cli, rows_ide)
    a = sum(f(e) for e in rows_cli); b_ = sum(f(e) for e in rows_ide)
    tab = [[a, len(rows_cli) - a], [b_, len(rows_ide) - b_]]
    chi, pc, _, _ = chi2_contingency(tab, correction=False)
    cmp_[lab] = {'CLI_minus_IDE_pp': r(100 * obs, 2), 'cluster_boot_CI_pp': [r(100 * lo, 2), r(100 * hi, 2)],
                 'boot_p': pb, 'episode_chi2_p': float(pc)}
    pvals.append((lab, pb))
# Holm (군집 부트스트랩 p, 15개 비교)
srt = sorted(pvals, key=lambda t: t[1])
m = len(srt)
adj = {}
run = 0
for i, (lab, p) in enumerate(srt):
    run = max(run, min(1, (m - i) * p))
    adj[lab] = float(run)
for lab in cmp_:
    cmp_[lab]['holm_p'] = adj[lab]
    cmp_[lab]['holm_sig_0.05'] = bool(adj[lab] < 0.05)
out['ide_vs_cli'] = cmp_
out['ide_vs_cli_bootstrap_floor_p'] = 1 / B

# SpecStory 안에서만 (IDE 대 SpecStory CLI)
sp_ide = [e for e in ann if e['source'] == 'specstory' and e['session_type'] == 'IDE']
sp_cli = [e for e in ann if e['source'] == 'specstory' and e['session_type'] == 'CLI']
swe = [e for e in ann if e['source'] == 'swe']
out['n_episodes_by_source_type'] = {'specstory_IDE': len(sp_ide), 'specstory_CLI': len(sp_cli), 'swe_CLI': len(swe)}
within = {}
for lab in ('S3', 'S5', 'S7', 'C6'):
    f = (lambda e, lab=lab: flag(e, lab))
    within[lab] = {'specstory_IDE': r(100 * np.mean([f(e) for e in sp_ide]), 2),
                   'specstory_CLI': r(100 * np.mean([f(e) for e in sp_cli]), 2),
                   'swe_CLI': r(100 * np.mean([f(e) for e in swe]), 2)}
    obs, lo, hi, pb = diff_ci(f, sp_cli, sp_ide)
    within[lab]['specstory_CLI_minus_IDE_pp'] = r(100 * obs, 2)
    within[lab]['cluster_boot_CI_pp'] = [r(100 * lo, 2), r(100 * hi, 2)]
out['within_specstory'] = within

# 세션당 턴 기준 비율
for t, rows in (('IDE', rows_ide), ('CLI', rows_cli)):
    ss = [x for x in ses if x['session_type'] == t]
    ep = Counter(ses_key(e) for e in rows)
    tot_turn = sum(x['user_turns'] for x in ss)
    out[f'per_turn_pooled_{t}'] = r(sum(ep.values()) / tot_turn, 4)
    per = [ep.get(ses_key(x), 0) / x['user_turns'] for x in ss if x['user_turns'] > 0]
    out[f'per_turn_mean_of_sessions_{t}'] = r(np.mean(per), 4)
    out[f'median_user_turns_{t}'] = float(np.median([x['user_turns'] for x in ss]))
    out[f'p95_user_turns_{t}'] = float(np.percentile([x['user_turns'] for x in ss], 95))

# ---------------- 4. 세션 길이 교란 ----------------
ses_turns = {ses_key(x): x['user_turns'] for x in ses}
bins = [(0, 1), (2, 3), (4, 7), (8, 15), (16, 10 ** 6)]
lenrows = []
for lo_, hi_ in bins:
    ss = [x for x in ses if lo_ <= x['user_turns'] <= hi_]
    k = sum(1 for x in ss if ses_key(x) in epi_ses)
    e_n = sum(len(epi_ses.get(ses_key(x), [])) for x in ss)
    tt = sum(x['user_turns'] for x in ss)
    lenrows.append({'user_turns': f'{lo_}-{hi_ if hi_ < 10**6 else "inf"}', 'sessions': len(ss),
                    'share_with_episode': r(k / len(ss)), 'episodes_per_user_turn': r(e_n / tt if tt else float('nan'), 4)})
out['by_session_length'] = lenrows
# 세션 길이 층별 IDE 대 CLI 에피소드 비율 (층 안에서도 차이가 남는가)
strat = {}
for lo_, hi_ in bins:
    for t in ('IDE', 'CLI'):
        ss = [x for x in ses if x['session_type'] == t and lo_ <= x['user_turns'] <= hi_]
        if not ss:
            continue
        k = sum(1 for x in ss if ses_key(x) in epi_ses)
        strat[f'{lo_}-{hi_ if hi_ < 10**6 else "inf"}/{t}'] = {'sessions': len(ss), 'share_with_episode': r(k / len(ss))}
out['session_with_episode_by_length_and_type'] = strat

# ---------------- 5. 세션 사이 지속성 (저장소 안 연속 세션) ----------------
by_repo = defaultdict(list)
for x in ses:
    by_repo[(x['source'], x['repository_id'])].append(x)
a_yes = a_n = b_yes = b_n = 0
for k, ls in by_repo.items():
    ls = sorted(ls, key=lambda x: (x['session_timestamp'], x['session_count_id']))
    for i in range(len(ls) - 1):
        cur = ses_key(ls[i]) in epi_ses
        nxt = ses_key(ls[i + 1]) in epi_ses
        if cur:
            a_n += 1; a_yes += nxt
        else:
            b_n += 1; b_yes += nxt
out['persistence_time_order'] = {'P_next|cur': r(a_yes / a_n, 3), 'n_cur': a_n, 'P_next|not_cur': r(b_yes / b_n, 3), 'n_not': b_n,
                                 'paper': [0.519, 0.336]}
a_yes = a_n = b_yes = b_n = 0
for k, ls in by_repo.items():
    ls = sorted(ls, key=lambda x: x['session_count_id'])
    for i in range(len(ls) - 1):
        cur = ses_key(ls[i]) in epi_ses
        nxt = ses_key(ls[i + 1]) in epi_ses
        if cur:
            a_n += 1; a_yes += nxt
        else:
            b_n += 1; b_yes += nxt
out['persistence_id_order'] = {'P_next|cur': r(a_yes / a_n, 3), 'P_next|not_cur': r(b_yes / b_n, 3)}
# 같은 길이(사용자 턴) 구간 안에서도 남는가: 다음 세션의 길이 층별
strat = defaultdict(lambda: [0, 0, 0, 0])
for k, ls in by_repo.items():
    ls = sorted(ls, key=lambda x: (x['session_timestamp'], x['session_count_id']))
    for i in range(len(ls) - 1):
        cur = ses_key(ls[i]) in epi_ses
        nxt = ses_key(ls[i + 1]) in epi_ses
        t = ls[i + 1]['user_turns']
        bn = next(f'{lo_}-{hi_ if hi_ < 10**6 else "inf"}' for lo_, hi_ in bins if lo_ <= t <= hi_)
        strat[bn][0 if cur else 2] += 1
        strat[bn][1 if cur else 3] += nxt
out['persistence_by_next_session_length'] = {bn: {'P(next|cur)': r(v[1] / v[0], 3) if v[0] else None, 'n_cur': v[0],
                                                  'P(next|not cur)': r(v[3] / v[2], 3) if v[2] else None, 'n_not': v[2]}
                                             for bn, v in sorted(strat.items())}
# 저장소 군집 부트스트랩: 차이
pairs_by_repo = {}
for k, ls in by_repo.items():
    ls = sorted(ls, key=lambda x: (x['session_timestamp'], x['session_count_id']))
    c = np.zeros(4)
    for i in range(len(ls) - 1):
        cur = ses_key(ls[i]) in epi_ses
        nxt = ses_key(ls[i + 1]) in epi_ses
        if cur:
            c[0] += 1; c[1] += nxt
        else:
            c[2] += 1; c[3] += nxt
    pairs_by_repo[k] = c
M = np.array(list(pairs_by_repo.values()))
M = M[(M[:, 0] + M[:, 2]) > 0]
ds = np.empty(B)
for b in range(B):
    s = M[rng.integers(0, len(M), len(M))].sum(0)
    ds[b] = s[1] / s[0] - s[3] / s[2]
tot = M.sum(0)
out['persistence_cluster_boot'] = {'diff': r(tot[1] / tot[0] - tot[3] / tot[2], 3), 'CI': [r(v, 3) for v in np.percentile(ds, [2.5, 97.5])],
                                   'repos_with_pairs': len(M)}

# ---------------- 6. 시간 추세 ----------------
def month(x):
    return x['session_timestamp'][:7]


mon = defaultdict(lambda: Counter())
mon_ep = Counter()
for e in ann:
    m_ = month(e)
    mon_ep[m_] += 1
    for lab in S[:7]:
        mon[m_][lab] += bool(e[lab])
    mon[m_]['CLI'] += e['session_type'] == 'CLI'
mon_ses = Counter(month(x) for x in ses)
mon_turn = Counter()
for x in ses:
    mon_turn[month(x)] += x['user_turns']
trend = {}
for m_ in sorted(mon_ep):
    if mon_ep[m_] > 400:
        trend[m_] = {'episodes': mon_ep[m_], 'sessions': mon_ses[m_], 'episodes_per_user_turn': r(mon_ep[m_] / mon_turn[m_], 4),
                     'CLI_share_of_episodes': r(mon[m_]['CLI'] / mon_ep[m_], 3),
                     **{lab + '_share': r(mon[m_][lab] / mon_ep[m_], 3) for lab in ('S3', 'S5', 'S7', 'S1')}}
out['monthly_trend_months_over_400'] = trend
# 일 단위 선형 회귀 기울기를 월 단위·저장소 군집으로 재추정: 개별 에피소드의 날짜 t, 지표 y 에 대한 OLS 기울기 (에피소드 수준)
import datetime as dt
def day(e):
    return dt.date.fromisoformat(e['session_timestamp'][:10]).toordinal()
sel = [e for e in ann if '2025-02' <= month(e) <= '2026-04']
t0 = min(day(e) for e in sel)
tt = np.array([day(e) - t0 for e in sel], float)
rid = np.array([ridx[e['repository_id']] for e in sel])
mod = np.array([e['session_type'] == 'CLI' for e in sel])
tr = {}
for lab in ('S1', 'S3', 'S4', 'S5', 'S7'):
    y = np.array([float(e[lab]) for e in sel])
    for name, mask in (('overall', np.ones(len(sel), bool)), ('IDE', ~mod), ('CLI', mod)):
        if mask.sum() < 100:
            continue
        slope = lambda t_, y_: np.polyfit(t_, y_, 1)[0]
        s0 = slope(tt[mask], y[mask])
        # 저장소 군집 부트스트랩 (에피소드 수준 OLS)
        rs = np.unique(rid[mask])
        groups = {g: np.where((rid == g) & mask)[0] for g in rs}
        bs = np.empty(500)
        for b in range(500):
            gg = rng.choice(rs, len(rs))
            ix = np.concatenate([groups[g] for g in gg])
            bs[b] = slope(tt[ix], y[ix])
        tr[f'{lab}/{name}'] = {'slope_per_100days_pp': r(100 * 100 * s0, 2),
                               'cluster_boot_CI_pp': [r(100 * 100 * v, 2) for v in np.percentile(bs, [2.5, 97.5])], 'n': int(mask.sum())}
out['symptom_share_trend_episode_level_cluster'] = tr
out['trend_note'] = '에피소드 단위 OLS (논문은 일 단위 점유율 회귀). 부트스트랩 B=500 저장소 군집.'

# ---------------- 7. S7 (부정확한 자기 보고) 상세 ----------------
s7 = [e for e in ann if e['S7']]
out['S7'] = {'n': len(s7), 'share': r(len(s7) / len(ann), 4),
             'S7_with_S3': r(sum(e['S3'] for e in s7) / len(s7), 4),
             'S7_with_S5': r(sum(e['S5'] for e in s7) / len(s7), 4),
             'S7_only_symptom': r(sum(1 for e in s7 if sum(bool(e[s]) for s in S) == 1) / len(s7), 4),
             'cause_C7_cannot_determine': r(sum(e['C7'] is not None for e in s7) / len(s7), 4),
             'damage_severity': {k: r(v / len(s7), 4) for k, v in sorted(Counter(e['damage_severity'] for e in s7).items())},
             'resolved_share': r(sum(e['resolution_status'] == 'RS1' for e in s7) / len(s7), 4),
             'resolver': dict(Counter(e['resolver'] for e in s7 if e['resolver'])),
             'IDE_share': r(sum(e['session_type'] == 'IDE' for e in s7) / len(s7), 4),
             'confidence': dict(Counter(e['confidence'] for e in s7)),
             'alignment_goal': dict(Counter(e['alignment_goal'] for e in s7))}
resolved_by_sym = {lab: r(sum(1 for e in ann if e[lab] and e['resolution_status'] == 'RS1') / sum(1 for e in ann if e[lab]), 4)
                   for lab in S[:7]}
out['resolved_share_by_symptom'] = resolved_by_sym
ds_by_sym = {lab: {k: r(v / sum(1 for e in ann if e[lab]), 4) for k, v in sorted(Counter(e['damage_severity'] for e in ann if e[lab]).items())}
             for lab in S[:7]}
out['damage_by_symptom'] = ds_by_sym
conf = Counter(e['confidence'] for e in ann)
out['confidence_dist'] = {k: r(v / len(ann), 4) for k, v in conf.items()}
out['alignment_goal_dist'] = {k: r(v / len(ann), 4) for k, v in Counter(e['alignment_goal'] for e in ann).items()}
# S7의 대수 비교: S7 에피소드 수 / (CLI 세션 수) — 한 세션에서 S7 보고된 비율은 위 S7_session_prevalence 참조
# 에피소드 한 건 단위 → 세션 단위 군집 보정: 세션당 에피소드 수
per_ses = Counter(ses_key(e) for e in ann)
out['episodes_per_episode_session'] = {'mean': r(np.mean(list(per_ses.values())), 2), 'median': float(np.median(list(per_ses.values()))),
                                       'max': max(per_ses.values())}

# ---------------- 8. 표 2·정밀도의 Wilson 재계산 ----------------
t2 = {'Symptom': (0.84, 100, (.76, .90)), 'Cause': (0.72, 100, (.63, .80)), 'Damage severity': (0.64, 100, (.54, .73)),
      'Damage locus': (0.86, 29, (.69, .95)), 'Resolution status': (0.96, 100, (.90, .98)), 'Resolver': (0.88, 34, (.73, .95))}
o = {}
for k, (acc, n, ci) in t2.items():
    kk = round(acc * n)
    w = wilson(kk, n)
    o[k] = {'k_over_n': f'{kk}/{n}', 'wilson': [r(w[0], 3), r(w[1], 3)], 'paper': list(ci)}
out['table2_wilson'] = o
accs = [v[0] for v in t2.values()]
out['table2_mean_acc'] = r(np.mean(accs), 4)
out['table2_pooled_acc'] = r(sum(round(a * n) for a, n, _ in t2.values()) / sum(n for _, n, _ in t2.values()), 4)
out['table2_mean_IRA'] = r(np.mean([0.79, 0.65, 0.71, 0.76, 0.92, 0.85]), 4)
out['precision'] = {'k': 186, 'n': 200, 'p': 0.93, 'wilson': [r(v, 3) for v in wilson(186, 200)], 'paper_ci': [0.89, 0.96]}
out['recall_scale_mean_1.77_n30'] = '0-2 척도, 평균 1.77, 부트스트랩 [1.57, 1.93] (분할표가 아니라 비율로 환산할 수 없음)'
# 검증기 프롬프트 절제: 새로 남은 30건 중 27 거짓양성
w = wilson(27, 30)
out['validation_ablation_new_retained'] = {'fp': '27/30', 'wilson': [r(v, 3) for v in w]}
# 검증 단계 보존율 변화에서 추정되는 "엄격 검증기" 몫
out['validation_ablation_implied'] = {'retention_full': 0.562, 'retention_core_only': 0.740,
                                     'extra_retained_share_of_all_extracted': r(0.740 - 0.562, 3),
                                     'implied_true_valid_among_extra_if_3_of_30': r(0.10, 2)}

# ---------------- 9. 라벨 기준선: 단순 규칙 ----------------
# (a) 상수 예측 정확도: 가장 흔한 값으로 맞출 때 일치율 (심각도, 해결 상태, 해결자)
base = {}
for name, key in (('damage_severity', 'damage_severity'), ('resolution_status', 'resolution_status')):
    c = Counter(e[key] for e in ann)
    base[name] = {'majority_label': c.most_common(1)[0][0], 'majority_rate': r(c.most_common(1)[0][1] / len(ann), 4)}
c = Counter(e['resolver'] for e in res)
base['resolver'] = {'majority_label': c.most_common(1)[0][0], 'majority_rate': r(c.most_common(1)[0][1] / len(res), 4)}
cs_ = Counter(e['damage_locus'] for e in sysd)
base['damage_locus'] = {'majority_label': cs_.most_common(1)[0][0], 'majority_rate': r(cs_.most_common(1)[0][1] / len(sysd), 4)}
out['majority_baselines_vs_LLM_judge_acc'] = {
    'damage_severity': {**base['damage_severity'], 'llm_acc': 0.64, 'human_IRA': 0.71},
    'damage_locus': {**base['damage_locus'], 'llm_acc': 0.86, 'human_IRA': 0.76},
    'resolution_status': {**base['resolution_status'], 'llm_acc': 0.96, 'human_IRA': 0.92},
    'resolver': {**base['resolver'], 'llm_acc': 0.88, 'human_IRA': 0.85},
    'note': '다수 라벨 상수 규칙의 일치율은 전체 라벨 파일 분포 기준이고, 사람 주석 표본(n=100, 29, 34) 분포와는 다를 수 있다. 정확도 비교는 참고용.'}

# 해결자 RV2의 정의적 성격: 해결 에피소드 중 RV2 비율 vs 이분 기준선
out['resolver_note'] = 'RV2 = 에이전트가 개발자 항의 뒤에 고침. 에피소드가 항의로 정의되므로 해결되면 RV2가 기본값(정의적).'


# ---------------- 10. 추가 점검 ----------------
# (a) 지속성: 저장소 안에서 세션 순서를 섞어도 같은 격차가 나오는가 (저장소 이질성만으로 설명되는 몫)
rngp = np.random.default_rng(7)
def gap(order_fn):
    a_y = a_n_ = b_y = b_n_ = 0
    for k, ls in by_repo.items():
        ls2 = order_fn(ls)
        for i in range(len(ls2) - 1):
            cur = ses_key(ls2[i]) in epi_ses
            nxt = ses_key(ls2[i + 1]) in epi_ses
            if cur:
                a_n_ += 1; a_y += nxt
            else:
                b_n_ += 1; b_y += nxt
    return a_y / a_n_ - b_y / b_n_
obs_gap = gap(lambda ls: sorted(ls, key=lambda x: (x['session_timestamp'], x['session_count_id'])))
perm = []
for _ in range(100):
    perm.append(gap(lambda ls: list(rngp.permutation(np.array(ls, dtype=object)))))
out['persistence_shuffle_within_repo'] = {'observed_gap': r(obs_gap, 3), 'shuffled_gap_mean': r(np.mean(perm), 3),
                                          'shuffled_gap_min_max': [r(min(perm), 3), r(max(perm), 3)], 'n_perm': 100}
# (b) 월별 에피소드/사용자 턴, 모달리티별, 세션 길이 평균
mm = {}
for m_ in sorted(mon_ses):
    row = {}
    for t in ('IDE', 'CLI'):
        ss = [x for x in ses if month(x) == m_ and x['session_type'] == t]
        if len(ss) < 200:
            continue
        tt_ = sum(x['user_turns'] for x in ss)
        en = sum(len(epi_ses.get(ses_key(x), [])) for x in ss)
        row[t] = {'sessions': len(ss), 'mean_user_turns': r(tt_ / len(ss), 2), 'episodes_per_user_turn': r(en / tt_, 4),
                  'share_with_episode': r(sum(1 for x in ss if ses_key(x) in epi_ses) / len(ss), 3)}
    if row:
        mm[m_] = row
out['monthly_by_modality'] = mm
# (c) 증상 점유율 월별 (S7, S3), 월 에피소드 수 400 초과 월
# (d) 에이전트별 (CLI 한정, 세션 수 500 이상)
ag = {}
for a in ('Claude Code', 'OpenCode', 'Codex'):
    rows = [e for e in ann if e['session_type'] == 'CLI' and e['agent'] == a]
    sess = sum(1 for x in ses if x['session_type'] == 'CLI' and x['agent'] == a)
    row = {'episodes': len(rows), 'sessions': sess, 'episodes_per_session': r(len(rows) / sess, 3)}
    for lab in ('S3', 'S5', 'S7'):
        k = sum(bool(e[lab]) for e in rows)
        w = wilson(k, len(rows))
        row[lab] = {'pct': r(100 * k / max(1, len(rows)), 2), 'wilson': [r(100 * w[0], 2), r(100 * w[1], 2)]}
    ag[a] = row
out['cli_by_agent'] = ag
out['cli_by_agent_note'] = '에이전트 간 비교는 저장소·과제·기간이 다른 관찰 자료라 모델 비교로 읽지 않는다. 논문도 모델별 분석을 하지 않았다.'
# (e) S7의 세션 길이 층별 유병률
s7_len = {}
for lo_, hi_ in bins:
    ss = [x for x in ses if lo_ <= x['user_turns'] <= hi_]
    k = sum(1 for x in ss if ses_key(x) in s7_sess)
    s7_len[f'{lo_}-{hi_ if hi_ < 10**6 else "inf"}'] = {'sessions': len(ss), 'S7_sessions': k, 'share': r(k / len(ss), 4)}
out['S7_by_session_length'] = s7_len
# (f) 심각도 라벨: 사람 표본(무작위 100건) 정확도 0.64에서 사람 기준 DS1 비율의 하한
#     LLM의 DS1 비율을 q=0.905라 하면 일치 = P(둘 다 DS1) + P(둘 다 비DS1) <= P(둘 다 DS1) + (1-q)
#     => P(LLM DS1 and gold DS1) >= acc - (1-q). 사람 기준 DS1 비율은 그 값 이상이다 (표본이 대표라는 가정).
q = sum(e['damage_severity'] == 'DS1' for e in ann) / len(ann)
out['severity_gold_DS1_lower_bound'] = {'LLM_DS1_share': r(q, 4), 'acc_point': 0.64, 'lower_bound_point': r(0.64 - (1 - q), 3),
                                        'acc_wilson_low': 0.542, 'lower_bound_wilson_low': r(0.542 - (1 - q), 3),
                                        'note': '표본이 무작위 100건이라는 가정. 사람 기준 DS1 비율이 하한 이상이라는 뜻일 뿐 상한은 없다. 표 4의 90.50%와 양립하는 사람 기준 DS1 비율의 범위는 약 [54.5%, 100%].'}

# (g) 상위 저장소 제외 민감도
top = [k for k, _ in epi_by_repo.most_common(10)]
rest = [e for e in ann if e['repository_id'] not in set(top)]
out['excluding_top10_repos_by_episodes'] = {'n_episodes': len(rest),
    **{lab: {'all': r(100 * sum(flag(e, lab) for e in ann) / len(ann), 2), 'excl': r(100 * sum(flag(e, lab) for e in rest) / len(rest), 2)} for lab in ('S1', 'S3', 'S5', 'S7')}}
top1 = epi_by_repo.most_common(1)[0]
out['top1_repo'] = {'episodes': top1[1], 'share': r(top1[1] / len(ann), 4)}
# SWE-chat 쪽 저장소 집중
swe_rep = Counter(e['repository_id'] for e in ann if e['source'] == 'swe')
out['swe_repo_concentration'] = {'repos': len(swe_rep), 'top1_share': r(swe_rep.most_common(1)[0][1] / sum(swe_rep.values()), 4), 'top10_share': r(sum(c for _, c in swe_rep.most_common(10)) / sum(swe_rep.values()), 4)}

# (h) 세션 안 증상 공출현 lift (세션 수준 이진 지표) 와 세션 사이 대각 전이 lift
sym_sess = {key: {lab: any(e[lab] for e in es) for lab in S[:7]} for key, es in epi_ses.items()}
n_s = len(sym_sess)
def lift(a, b):
    pa = sum(v[a] for v in sym_sess.values()) / n_s
    pb = sum(v[b] for v in sym_sess.values()) / n_s
    pab = sum(v[a] and v[b] for v in sym_sess.values()) / n_s
    return pab / (pa * pb)
out['within_session_lift'] = {'S2-S4': r(lift('S2', 'S4'), 2), 'S5-S7': r(lift('S5', 'S7'), 2), 'S3-S5': r(lift('S3', 'S5'), 2), 'S3-S1': r(lift('S3', 'S1'), 2),
                              'paper': {'S2-S4': 1.39, 'S5-S7': 1.20, 'S3-S5': 0.71, 'S3-S1': 0.75}}
trans = {a: [0, 0] for a in S[:7]}
pairs = []
for k, ls in by_repo.items():
    ls = sorted(ls, key=lambda x: (x['session_timestamp'], x['session_count_id']))
    for i in range(len(ls) - 1):
        a_, b_ = ses_key(ls[i]), ses_key(ls[i + 1])
        if a_ in sym_sess and b_ in sym_sess:
            pairs.append((sym_sess[a_], sym_sess[b_]))
npair = len(pairs)
diag = {}
for lab in S[:7]:
    pb = sum(b[lab] for _, b in pairs) / npair
    pa = sum(a[lab] for a, _ in pairs) / npair
    pab = sum(a[lab] and b[lab] for a, b in pairs) / npair
    diag[lab] = r(pab / (pa * pb), 2)
out['transition_diag_lift'] = {'n_pairs': npair, 'recomputed': diag, 'paper': {'S1': 1.35, 'S2': 1.13, 'S3': 1.13, 'S4': 1.36, 'S5': 1.61, 'S6': 4.10, 'S7': 1.25}}

# (i) S1(오진)과 S7(자기 보고)의 동시 출현: 틀린 진단이 거짓 보증으로 이어지는지에 대한 간접 정보
s1_ep = [e for e in ann if e['S1']]
out['S1_S7_cooccurrence'] = {'episodes_S1': len(s1_ep), 'P(S7|S1)_episode': r(sum(bool(e['S7']) for e in s1_ep) / len(s1_ep), 4),
                             'P(S7)_episode': r(sum(bool(e['S7']) for e in ann) / len(ann), 4),
                             'session_level_lift': r(lift('S1', 'S7'), 3)}

json.dump(out, open(os.path.join(HERE, 'recompute_results.json'), 'w'), ensure_ascii=False, indent=1, default=str)
print('done; keys', len(out))
