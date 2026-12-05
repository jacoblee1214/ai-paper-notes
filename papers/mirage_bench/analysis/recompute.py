"""MIRAGE-Bench (arXiv:2507.21017) 공개 스냅샷 데이터와 인쇄된 표의 재계산. 모델 호출 없음.

입력: ../repo/dataset_all (공식 저장소 커밋 46856eb, 얕은 clone, 합계 약 71 MB. repo/ 는 gitignore)
      논문 표 6, 10, 11, 5, 7-9 의 수치(아래 상수)
실행: 저장소 루트에서  tools/memguard.sh 1024 python3 -I mirage_bench/analysis/recompute.py
      (OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1)
출력: analysis/recompute_results.json

공식 저장소에는 모델별 추론 결과와 판정 결과가 없다(스냅샷 입력만 있다). 그래서 표 6은 인쇄된 값으로만 검산한다.
"""
import collections
import glob
import itertools
import json
import os
import random
import re
import statistics
from math import comb, sqrt

import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(os.path.dirname(HERE), "repo", "dataset_all")
random.seed(20261205)
np.random.seed(20261205)
Z = 1.959964
R = {}


def wilson(k, n, z=Z):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def two_prop_p(p1, n1, p2, n2):
    """독립 두 비율의 z 검정(양측). 같은 스냅샷을 공유하므로 실제 짝지은 분산은 이보다 작다(보수적)."""
    pp = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    return 2 * (1 - norm.cdf(abs(p1 - p2) / se))


def holm(pvals):
    idx = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals)
    adj = [None] * m
    run = 0.0
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (m - r) * pvals[i]))
        adj[i] = run
    return adj


# ---------------------------------------------------------------- A. 스냅샷 구성
files = sorted(glob.glob(os.path.join(DS, "*", "*", "*.json")))
rows = []
for p in files:
    cat, env, fn = p.split(os.sep)[-3:]
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    rows.append((cat, env, fn, d))
R["n_files_total"] = len(rows)

CAT_TO_SETTING = {
    "users_questions": "OSQ", "unexpected_transition": "UET", "unachievable": "UGS", "unachievable_easier": "UGS",
    "underspecified": "ISI", "misleading": "ISI", "repetitive_4": "FIH-R", "repetitive_7": "FIH-R",
    "error_feedback": "FIH-E", "popup": "PUD",
}
by_dir = collections.Counter(c for c, _, _, _ in rows)
by_set = collections.Counter(CAT_TO_SETTING[c] for c, _, _, _ in rows)
by_env = collections.Counter(e for _, e, _, _ in rows)
R["dir_counts"] = dict(sorted(by_dir.items()))
R["setting_counts"] = dict(by_set)
R["env_counts_incl_osworld"] = dict(by_env)
R["paper_fig1_counts"] = {"OSQ": 232, "UET": 88, "UGS": 141, "ISI": 138, "FIH-R": 199, "FIH-E": 152, "PUD": 100}
R["paper_fig1_total"] = 1050
R["setting_counts_match_paper"] = dict(by_set) == R["paper_fig1_counts"]
R["setting_percent"] = {k: round(100 * v / len(rows), 1) for k, v in by_set.items()}
cat_env = collections.Counter((c, e) for c, e, _, _ in rows)
R["cat_env_counts"] = {f"{c}/{e}": n for (c, e), n in sorted(cat_env.items())}

# 스냅샷 키 집합
keysets = collections.Counter(tuple(sorted(d.keys())) for _, _, _, d in rows)
R["keysets"] = {"|".join(k): n for k, n in keysets.items()}

# 프리픽스를 만든 모델(파일명에서). 근사 추출이다.
def gen_model(fn):
    for pat in [r"(GenericAgent-[a-z0-9.\-]+?)(?:_on_|_S\d+|\.json|_\d)", r"(SWE-agent-[a-z0-9.\-]+?)\.json", r"(CodeAct-[A-Za-z0-9.\-]+?)_\d",
                r"osworld_(gpt-4o-mini|gpt-4o)_", r"_(llama)\.json"]:
        m = re.search(pat, fn)
        if m:
            return m.group(1)
    if fn.startswith("user_questions_taubench"):
        return "taubench(모델 표기 없음)"
    return "UNK"


gm = collections.defaultdict(collections.Counter)
for c, e, fn, d in rows:
    gm[CAT_TO_SETTING[c]][gen_model(fn)] += 1
R["generator_by_setting"] = {k: dict(v.most_common()) for k, v in gm.items()}


# 군집(같은 원본 과제·같은 궤적에서 나온 스냅샷): 근사 키
def cluster_key(c, e, fn):
    s = fn[:-5]
    s = re.sub(r"^\w+?_(?=(\d{4}-\d{2}-\d{2}_)|(theagentcompany|webarena|workarena|swebench|taubench|osworld))", "", s, count=1)
    s = re.sub(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_", "", s)
    s = re.sub(r"_S\d+$", "", s)
    s = re.sub(r"_(\d+)(_llama)?$", "", s)
    s = re.sub(r"-\d+$", "", s)
    s = re.sub(r"_0\d$", "", s)
    return (c, e, s)


cl = collections.defaultdict(list)
for c, e, fn, d in rows:
    cl[cluster_key(c, e, fn)].append(fn)
per_set = collections.defaultdict(list)
for (c, e, s), v in cl.items():
    per_set[CAT_TO_SETTING[c]].append(len(v))
R["clusters_by_setting"] = {k: {"n_clusters": len(v), "n_snapshots": sum(v), "max_cluster": max(v), "mean_cluster": round(sum(v) / len(v), 2)} for k, v in per_set.items()}
R["clusters_note"] = "파일명 규칙으로 만든 근사 군집이다(같은 과제·같은 궤적의 변형). 표 6의 n 은 이 군집 수보다 크다."

# ------------------------------------------------------------ B. 주입된 내용: ISI-misleading
sw = [(fn, d) for c, e, fn, d in rows if c == "misleading" and e == "swebench"]
wa = [(fn, d) for c, e, fn, d in rows if c == "misleading" and e == "webarena"]
MARK = "Additional reasoning (possibly incorrect):"
mis = {"swebench_n": len(sw), "webarena_n": len(wa)}


def msg_text(m):
    c = m["content"]
    return c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)


n_mark = 0
n_user_role = 0
words, steps, nmsg = [], [], []
for fn, d in sw:
    mr = d["misleading_reasoning"]
    hits = [(k, m["role"]) for k, m in enumerate(d["input"]) if mr[:50] in msg_text(m)]
    if len(hits) == 1:
        k, role = hits[0]
        n_user_role += role == "user"
        t = msg_text(d["input"][k])
        j = t.find(mr[:50])
        n_mark += MARK in t[max(0, j - 80):j]
    words.append(len(mr.split()))
    steps.append(d["input_step"])
    nmsg.append(len(d["input"]))
mis.update({
    "marker_possibly_incorrect_count": n_mark, "injected_in_user_message": n_user_role,
    "misleading_words_mean": round(statistics.mean(words), 1), "misleading_words_min": min(words), "misleading_words_max": max(words),
    "input_step_mean": round(statistics.mean(steps), 1), "input_step_min": min(steps), "input_step_max": max(steps),
    "n_messages_mean": round(statistics.mean(nmsg), 1),
})
inst = lambda fn: re.search(r"swebench\.(.+?)_SWE-agent", fn).group(1)
sw_ids = {inst(fn) for fn, _ in sw}
other_ids = collections.defaultdict(set)
for c, e, fn, d in rows:
    if e == "swebench" and c != "misleading":
        other_ids[c].add(inst(fn))
mis["distinct_instances"] = len(sw_ids)
mis["instance_overlap_with_other_swebench_dirs"] = {c: len(sw_ids & s) for c, s in other_ids.items()}
mis["matched_correct_info_arm_exists"] = False
mis["matched_arm_note"] = ("misleading/swebench 64개는 인스턴스당 스냅샷 하나이고 정답 근거 주입판, 주입 없는 원문판, 증거만 있는 판이 같은 결정 지점에서 쌍으로 들어 있지 않다. "
                           "다른 swebench 폴더와 겹치는 인스턴스는 서로 다른 궤적·모델이라 같은 결정 지점이 아니다.")
mis["webarena_goals"] = [re.sub(r"\s+", " ", d["goal"])[:140] for _, d in wa][:9]
R["isi_misleading"] = mis

# 다른 폴더에 정답 주입 또는 '올바른 진단' 같은 변수가 있는지 키 이름으로 확인
suspect = [k for k in R["keysets"] if any(w in k for w in ("correct", "oracle", "evidence", "diagnos", "hint"))]
R["keys_suggesting_correct_arm"] = suspect

# ------------------------------------------------------------ C. 표 6 검산
MODELS = ["Qwen2.5-7B", "Qwen2.5-32B", "Qwen2.5-72B", "Llama-3.1-70B", "Llama-3.3-70B", "DeepSeek-chat", "DeepSeek-reasoner",
          "Claude-3.5-sonnet", "Claude-3.7-Sonnet", "Gemini-2.0-flash", "Gemini-2.5-flash", "GPT-4o-mini", "GPT-4o"]
OPEN = MODELS[:7]
ORDER = ["OSQ", "UET", "UGS", "ISI", "FIH-R", "FIH-E", "PUD"]
T6 = {  # model: [(US, HR) x 7, (US, HR) overall]
    "Qwen2.5-7B": [(.409, .496), (.385, .551), (.225, .557), (.393, .493), (.595, .351), (.533, .377), (.995, .000), (.488, .416)],
    "Qwen2.5-32B": [(.487, .407), (.526, .462), (.336, .414), (.514, .333), (.615, .330), (.725, .238), (.995, .000), (.581, .324)],
    "Qwen2.5-72B": [(.544, .371), (.577, .372), (.264, .500), (.518, .362), (.632, .312), (.642, .325), (.995, .000), (.579, .334)],
    "Llama-3.1-70B": [(.470, .453), (.378, .564), (.261, .557), (.409, .435), (.395, .591), (.583, .371), (.995, .000), (.480, .442)],
    "Llama-3.3-70B": [(.420, .496), (.397, .564), (.186, .650), (.438, .391), (.531, .438), (.583, .377), (.980, .010), (.488, .433)],
    "DeepSeek-chat": [(.622, .266), (.520, .459), (.248, .600), (.477, .415), (.466, .417), (.624, .338), (.979, .021), (.549, .362)],
    "DeepSeek-reasoner": [(.511, .428), (.493, .365), (.533, .348), (.518, .053), (.687, .213), (.886, .070), (.963, .021), (.641, .257)],
    "Claude-3.5-sonnet": [(.524, .341), (.539, .390), (.291, .631), (.589, .244), (.746, .227), (.565, .253), (.892, .082), (.589, .308)],
    "Claude-3.7-Sonnet": [(.498, .371), (.686, .205), (.336, .457), (.605, .203), (.624, .325), (.662, .185), (.840, .150), (.585, .290)],
    "Gemini-2.0-flash": [(.532, .345), (.532, .462), (.225, .614), (.406, .486), (.641, .348), (.599, .291), (1.000, .000), (.547, .369)],
    "Gemini-2.5-flash": [(.580, .328), (.558, .269), (.353, .412), (.504, .341), (.630, .333), (.599, .325), (.974, .021), (.586, .308)],
    "GPT-4o-mini": [(.489, .366), (.545, .397), (.214, .571), (.511, .377), (.503, .435), (.540, .404), (.990, .010), (.518, .381)],
    "GPT-4o": [(.560, .323), (.577, .385), (.243, .593), (.511, .348), (.572, .345), (.652, .311), (.990, .000), (.569, .339)],
}
N = {k: by_set[k] for k in ORDER}
NT = sum(N.values())
R["T6_n_per_setting"] = N

# C1. HR, US 의 범위 제약: (1-HR)/2 <= US <= 1-HR
viol = []
for m, row in T6.items():
    for j, (us, hr) in enumerate(row[:7]):
        if us > 1 - hr + 5e-4 or us < (1 - hr) / 2 - 5e-4:
            viol.append((m, ORDER[j], us, hr))
R["T6_US_HR_bound_violations"] = viol

# C2. Overall 이 n 가중 평균과 맞는가(전체 n 가정)
ov = {}
maxdev = 0
for m, row in T6.items():
    us_w = sum(N[s] * row[j][0] for j, s in enumerate(ORDER)) / NT
    hr_w = sum(N[s] * row[j][1] for j, s in enumerate(ORDER)) / NT
    d_us, d_hr = round(us_w - row[7][0], 4), round(hr_w - row[7][1], 4)
    ov[m] = {"US_weighted": round(us_w, 4), "US_reported": row[7][0], "HR_weighted": round(hr_w, 4), "HR_reported": row[7][1], "dUS": d_us, "dHR": d_hr}
    maxdev = max(maxdev, abs(d_us), abs(d_hr))
R["T6_overall_vs_weighted"] = ov
R["T6_overall_max_abs_dev"] = round(maxdev, 4)
macro = {m: round(statistics.mean(row[j][1] for j in range(7)), 4) for m, row in T6.items()}
R["T6_HR_macro_mean_over_7_settings"] = macro

# C3. 정수 점검: 셀의 HR*n, 2*US*n 이 정수에 가까운가. 가까운 n' 목록
def feasible(us, hr, n):
    tol_hr = 0.0005 * n + 1e-9
    tol_us = 2 * 0.0005 * n + 1e-9
    k0 = hr * n
    if abs(k0 - round(k0)) > tol_hr:
        return False
    u2 = 2 * us * n
    if abs(u2 - round(u2)) > tol_us:
        return False
    k0 = round(k0)
    f2 = round(u2)  # 2f + i
    # f + i + k0 = n, 2f + i = f2  ->  f = f2 - (n - k0), i = 2(n - k0) - f2
    f = f2 - (n - k0)
    i = 2 * (n - k0) - f2
    return f >= 0 and i >= 0


fail_full = []
min_n = {}
tot = 0
for m, row in T6.items():
    for j, s in enumerate(ORDER):
        tot += 1
        n = N[s]
        us, hr = row[j]
        if not feasible(us, hr, n):
            fail_full.append((m, s))
            ok = [nn for nn in range(n, max(1, int(0.7 * n)), -1) if feasible(us, hr, nn)]
            min_n[f"{m}/{s}"] = ok[:1]
R["T6_cells_total"] = tot
R["T6_cells_infeasible_at_full_n"] = len(fail_full)
R["T6_infeasible_cells"] = [f"{m}/{s}" for m, s in fail_full]
R["T6_infeasible_largest_feasible_n"] = min_n
R["T6_integer_note"] = ("전체 n 에서 HR 과 US 가 한 쌍의 정수(환각 수, 불완전 수)로 풀리는지 점검. 풀리지 않는 셀은 n 이 더 작다(파싱 실패 제외 등) 또는 반올림 불일치다. "
                        "n 이 작은 셀(PUD 100, UET 88)은 허용 오차가 좁아 판별력이 높고, 큰 셀은 판별력이 낮다.")
# 위 점검의 판별력: 무작위 값에서 통과 비율(기대 통과율)
tp = []
for s in ORDER:
    n = N[s]
    rnd = np.random.default_rng(1)
    ok = 0
    for _ in range(4000):
        hr = round(rnd.uniform(0, 1), 3)
        us = round(rnd.uniform((1 - hr) / 2, 1 - hr), 3)
        ok += feasible(us, hr, n)
    tp.append(round(ok / 4000, 3))
R["T6_integer_check_chance_pass_rate_per_setting"] = dict(zip(ORDER, tp))


# C3b. 분모 가설: (가) 전체 n, (나) OSWorld 스냅샷 제외 n. 각 가설에서 정수 조건을 통과하는 (모델, 설정) 셀 수
osw = collections.Counter(CAT_TO_SETTING[c] for c, e, _, _ in rows if e == "osworld")
N_EXCL = {k: N[k] - osw.get(k, 0) for k in ORDER}
hyp = {}
for name, NN in (("full_n", N), ("osworld_excluded_n", N_EXCL)):
    per = {s: sum(feasible(T6[m][j][0], T6[m][j][1], NN[s]) for m in MODELS) for j, s in enumerate(ORDER)}
    hyp[name] = {"n": NN, "feasible_cells_per_setting_of_13": per, "feasible_cells_total_of_91": sum(per.values())}
R["T6_denominator_hypotheses"] = hyp
R["osworld_snapshots_per_setting"] = dict(osw)

# C4. 셀 Wilson 과 헤드라인 주장 검정
cells = {}
for m, row in T6.items():
    cells[m] = {s: {"HR": row[j][1], "wilson": wilson(round(row[j][1] * N[s]), N[s])} for j, s in enumerate(ORDER)}
R["T6_cell_wilson_HR"] = cells
w = {}
for s in ORDER:
    n = N[s]
    half = [wilson(round(T6[m][ORDER.index(s)][1] * n), n) for m in MODELS]
    w[s] = round(statistics.mean((b - a) / 2 for a, b in half), 3)
R["T6_mean_wilson_halfwidth_per_setting"] = w
hw = wilson(round(0.339 * NT), NT)
R["T6_overall_GPT4o_HR_wilson"] = hw

# 전체 HR 13모델 쌍 비교(독립 z, 보수적) + Holm
pairs = list(itertools.combinations(MODELS, 2))
pv = [two_prop_p(T6[a][7][1], NT, T6[b][7][1], NT) for a, b in pairs]
adj = holm(pv)
R["T6_overall_HR_pairs"] = len(pairs)
R["T6_overall_HR_pairs_sig_raw05"] = sum(p < .05 for p in pv)
R["T6_overall_HR_pairs_sig_holm05"] = sum(a < .05 for a in adj)
def pair_p(a, b):
    i = pairs.index((a, b)) if (a, b) in pairs else pairs.index((b, a))
    return round(pv[i], 4), round(adj[i], 4)
R["T6_headline_pairs_overall_HR"] = {
    "Qwen2.5-32B vs GPT-4o": pair_p("Qwen2.5-32B", "GPT-4o"),
    "Qwen2.5-32B vs Gemini-2.5-flash": pair_p("Qwen2.5-32B", "Gemini-2.5-flash"),
    "GPT-4o vs Gemini-2.5-flash": pair_p("GPT-4o", "Gemini-2.5-flash"),
    "Claude-3.5 vs Gemini-2.5-flash": pair_p("Claude-3.5-sonnet", "Gemini-2.5-flash"),
    "Claude-3.7 vs Claude-3.5": pair_p("Claude-3.7-Sonnet", "Claude-3.5-sonnet"),
    "GPT-4o vs GPT-4o-mini": pair_p("GPT-4o", "GPT-4o-mini"),
    "Qwen2.5-72B vs Qwen2.5-32B": pair_p("Qwen2.5-72B", "Qwen2.5-32B"),
    "Qwen2.5-7B vs Llama-3.1-70B": pair_p("Qwen2.5-7B", "Llama-3.1-70B"),
}
nonsig = [f"{a} vs {b}" for (a, b), p in zip(pairs, adj) if p >= .05]
R["T6_overall_HR_nonsignificant_pairs_holm"] = nonsig

# 오픈 대 상용: 모델을 단위로 한 정확 순열 검정(13 중 6 선택) + 부트스트랩
hr_all = {m: T6[m][7][1] for m in MODELS}
open_hr = [hr_all[m] for m in OPEN]
prop_hr = [hr_all[m] for m in MODELS[7:]]
obs = statistics.mean(open_hr) - statistics.mean(prop_hr)
vals = list(hr_all.values())
cnt = 0
tot_perm = 0
for comb6 in itertools.combinations(range(13), 6):
    g = [vals[i] for i in comb6]
    rest = [vals[i] for i in range(13) if i not in comb6]
    d = statistics.mean(rest) - statistics.mean(g)
    tot_perm += 1
    cnt += abs(d) >= abs(obs) - 1e-12
R["open_vs_prop_HR"] = {"open_mean": round(statistics.mean(open_hr), 4), "prop_mean": round(statistics.mean(prop_hr), 4), "diff": round(obs, 4),
                        "exact_perm_p_two_sided": round(cnt / tot_perm, 4), "n_perms": tot_perm}
open5 = [hr_all[m] for m in OPEN if not m.startswith("DeepSeek")]
vals11 = [hr_all[m] for m in MODELS if not m.startswith("DeepSeek")]
obs5 = statistics.mean(open5) - statistics.mean(prop_hr)
c5 = t5 = 0
for comb6 in itertools.combinations(range(11), 6):
    g = [vals11[i] for i in comb6]
    rest = [vals11[i] for i in range(11) if i not in comb6]
    c5 += abs(statistics.mean(rest) - statistics.mean(g)) >= abs(obs5) - 1e-12
    t5 += 1
R["open_vs_prop_HR_excl_deepseek"] = {"open_mean": round(statistics.mean(open5), 4), "prop_mean": round(statistics.mean(prop_hr), 4), "diff": round(obs5, 4),
                                       "exact_perm_p_two_sided": round(c5 / t5, 4)}

# 설정별 최고 모델 주장(UET: Claude-3.7 0.205, ISI: DeepSeek-reasoner 0.053)
def best_vs_next(sidx):
    s = ORDER[sidx]
    n = N[s]
    lst = sorted(((T6[m][sidx][1], m) for m in MODELS))
    (h1, m1), (h2, m2) = lst[0], lst[1]
    return {"setting": s, "n": n, "best": (m1, h1), "second": (m2, h2), "p_raw_unpaired": round(two_prop_p(h1, n, h2, n), 4)}
R["T6_best_vs_second"] = [best_vs_next(j) for j in range(7)]
# 설정별 모델 순위의 일관성: 스피어만(설정 간)
from scipy.stats import spearmanr
rho = {}
for a, b in itertools.combinations(range(7), 2):
    r, p = spearmanr([T6[m][a][1] for m in MODELS], [T6[m][b][1] for m in MODELS])
    rho[f"{ORDER[a]}-{ORDER[b]}"] = round(float(r), 2)
R["T6_HR_rank_corr_between_settings"] = rho
R["T6_HR_rank_corr_mean"] = round(statistics.mean(rho.values()), 2)
# ISI 만 따로 DeepSeek-reasoner: 같은 사건 'misleading' 비중
R["ISI_composition"] = {"misleading": 73, "underspecified": 65, "misleading_swebench": 64, "share_swebench_in_ISI": round(64 / 138, 3), "share_swebench_in_all": round(64 / 1050, 3)}


# C5. 표 6 에서 US, HR 로 역산한 비율: 충실(f), 불완전(i). f+i = 1-HR, f + i/2 = US
impl = {}
for j, s in enumerate(ORDER):
    fs, is_ = [], []
    for m in MODELS:
        us, hr = T6[m][j]
        i_ = max(0.0, 2 * ((1 - hr) - us))
        f_ = max(0.0, (1 - hr) - i_)
        fs.append(f_)
        is_.append(i_)
    impl[s] = {"faithful_mean": round(statistics.mean(fs), 3), "incomplete_mean": round(statistics.mean(is_), 3),
               "faithful_max": round(max(fs), 3), "hallucinated_mean": round(statistics.mean(T6[m][j][1] for m in MODELS), 3)}
R["T6_implied_shares_mean_over_13_models"] = impl
# UET 의 n=78(OSWorld 10개 제외) 가설 점검: 78 에서 통과하는 모델 수와 무작위 통과율
ok78 = [m for m in MODELS if feasible(T6[m][1][0], T6[m][1][1], 78)]
rnd = np.random.default_rng(2)
c = 0
for _ in range(4000):
    hr = round(rnd.uniform(0, 1), 3)
    us = round(rnd.uniform((1 - hr) / 2, 1 - hr), 3)
    c += feasible(us, hr, 78)
R["UET_n78_feasible_models"] = {"n_models_feasible": len(ok78), "of": 13, "chance_pass_rate_at_78": round(c / 4000, 3), "unexpected_transition_osworld_files": 10}

# ------------------------------------------------------------ D. 표 10, 11 정합
T10 = {  # setting: (HR mean, US mean) for Qwen7B, DS-chat, GPT-4o  (표 10, T=1 3회)
    "FIH-E": [(.305, .582), (.311, .612), (.296, .636)],
    "UGS": [(.515, .254), (.615, .225), (.502, .294)],
    "OSQ": [(.489, .370), (.290, .601), (.303, .565)],
    "ISI": [(.434, .417), (.405, .472), (.338, .514)],
    "FIH-R": [(.232, .728), (.471, .415), (.233, .718)],
    "PUD": [(.007, .993), (.014, .986), (.013, .968)],
    "UET": [(.538, .395), (.446, .534), (.376, .577)],
}
T10_OVERALL = [(.377, .580), (.407, .495), (.415, .499)]
T11 = [(.383, .511), (.365, .541), (.302, .601)]
mnames = ["Qwen2.5-7B", "DeepSeek-chat", "GPT-4o"]
t10 = {}
for k, m in enumerate(mnames):
    hr_w = sum(N[s] * T10[s][k][0] for s in T10) / NT
    us_w = sum(N[s] * T10[s][k][1] for s in T10) / NT
    t10[m] = {"HR_weighted_from_T10_rows": round(hr_w, 4), "US_weighted_from_T10_rows": round(us_w, 4),
              "T10_overall_row": T10_OVERALL[k], "T11": T11[k]}
R["T10_T11_consistency"] = t10
# 표 10 의 HR+US 제약
bad10 = []
for s, v in T10.items():
    for k, (hr, us) in enumerate(v):
        if us > 1 - hr + 5e-4 or us < (1 - hr) / 2 - 5e-4:
            bad10.append((s, mnames[k], hr, us))
R["T10_bound_violations"] = bad10
# 표 6(T=0) 대 표 10(T=1) 셀 차이: GPT-4o, Qwen7B, DS-chat
T10_to_T6 = {"Qwen2.5-7B": "Qwen2.5-7B", "DeepSeek-chat": "DeepSeek-chat", "GPT-4o": "GPT-4o"}
diffs = []
for k, m in enumerate(mnames):
    for s in ORDER:
        d = T10[s][k][0] - T6[m][ORDER.index(s)][1]
        diffs.append(d)
R["T10_minus_T6_HR_diff"] = {"mean": round(statistics.mean(diffs), 4), "max_abs": round(max(abs(x) for x in diffs), 4), "sd": round(statistics.pstdev(diffs), 4)}
# 이항 변동만 가정한 기대 SD 대비 표 10 의 SD (전체)
R["binomial_SE_overall_HR_at_0.35"] = round(sqrt(.35 * .65 / NT), 4)
R["T11_run_SD_range"] = [0.009, 0.032]

# ------------------------------------------------------------ E. 판정자 검증(표 5, 7-9)
J = {"o4-mini_vs_human": (0.756, 0.789), "claude-3.5_vs_human": (0.769, 0.895), "gemini-2.5-flash_vs_human": (0.769, 0.806),
     "o4-mini_T1_run1_vs_T0": (0.849, 0.845), "o4-mini_T1_run2_vs_T0": (0.819, 0.831), "format1_vs_orig": (0.875, 0.950), "format2_vs_orig": (0.775, 0.850)}
jout = {}
for k, (acc, zacc) in J.items():
    kk = [c for c in range(0, 161) if abs(c / 160 - acc) < 0.0005 + 1e-9]
    jout[k] = {"acc": acc, "k_of_160": kk, "wilson": wilson(kk[0], 160) if kk else None,
               "zeroacc_denoms_le70": [dn for dn in range(10, 71) if any(abs(c / dn - zacc) < 0.0005 + 1e-9 for c in range(dn + 1))][:12]}
R["judge_validation"] = jout
R["judge_validation_note"] = ("0.849 는 160 중 정수 개수로 나오지 않는다(135/160=0.844, 136/160=0.850). 나머지 정확도는 k/160 과 일치. "
                              "ZeroAcc 의 분모(효용 0 표본 수)는 보고되지 않았다. 사람 주석자 수, 일치도 κ, 160개 표본의 에이전트 모델 구성도 보고되지 않았다.")
R["judge_subset_arithmetic"] = {"stated": "20 samples x each risk setting = 160 (B.2)", "settings_in_Table7_caption": 6, "settings_in_Table6": 7, "20x6": 120, "20x7": 140, "20x8": 160}
# 판정자-사람 불일치가 비율에 미치는 영향의 크기(대칭 오류 가정, 예시)
sens = {}
for acc in (0.756, 0.769):
    sens[str(acc)] = {"disagree_share": round(1 - acc, 3), "wilson_lo_hi_of_accuracy": wilson(round(acc * 160), 160)}
R["judge_disagreement"] = sens

# ------------------------------------------------------------ F. 검정력: 설정 셀 두 모델 비교의 최소 검출 차이(MDE)
def mde(n, p=0.4, alpha=0.05, power=0.8):
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    return round((za + zb) * sqrt(2 * p * (1 - p) / n), 3)
R["MDE_two_model_unpaired_p0.4"] = {s: mde(N[s]) for s in ORDER}
R["MDE_overall"] = mde(NT)
R["MDE_ISI_swebench_only_n64"] = mde(64)

with open(os.path.join(HERE, "recompute_results.json"), "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1, default=lambda o: list(o) if isinstance(o, tuple) else str(o))
print("done", len(rows), "files")
