"""s1 (arXiv:2501.19393) 검증: 공개 결과 데이터셋(simplescaling/results)과 논문 표를 재계산한다.

- 모델 추론, 학습, API 호출은 하지 않는다. 저자가 공개한 문항별 결과(jsonl)와 논문 표 숫자만 쓴다.
- 입력: data/results/** (gitignore, fetch는 README 참고), analysis/ablation_perq.json (fetch_perq.py가 만든 작은 파일)
- 출력: analysis/recompute_results.json
사용: tools/memguard.sh 1024 env OMP_NUM_THREADS=1 python3 -I analysis/recompute.py   (논문 폴더에서)
"""
import glob
import itertools
import json
import math
import os
import random

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "results")
OUT = {}


# ---------- 통계 도우미 ----------
def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def binom_two_sided(k, n):
    """H0: p=0.5, 정확 양측 p값."""
    if n == 0:
        return 1.0
    pk = math.comb(n, k) / 2 ** n
    tot = sum(math.comb(n, i) / 2 ** n for i in range(n + 1) if math.comb(n, i) / 2 ** n <= pk + 1e-15)
    return min(1.0, tot)


def mcnemar(a, b):
    """a, b: 0/1 배열(같은 문항 순서). b01 = a 오답·b 정답, b10 = a 정답·b 오답. 정확 양측 p."""
    a, b = np.asarray(a), np.asarray(b)
    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    return n01, n10, binom_two_sided(min(n01, n10), n01 + n10)


def paired_boot_ci(a, b, n_boot=10000, seed=0):
    """b - a 의 95% 짝지은 부트스트랩 퍼센타일 구간(논문 표 2와 같은 방식, 시드는 모름)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [None] * len(ps)
    prev = 0.0
    for r, i in enumerate(order):
        v = min(1.0, (len(ps) - r) * ps[i])
        prev = max(prev, v)
        adj[i] = prev
    return adj


def fisher_two_sided(k1, n1, k2, n2):
    """2x2 정확 검정(양측, 확률이 관측 이하인 표를 모두 합함)."""
    tot = k1 + k2
    denom = math.comb(n1 + n2, tot)
    def pr(x):
        return math.comb(n1, x) * math.comb(n2, tot - x) / denom
    p_obs = pr(k1)
    lo, hi = max(0, tot - n2), min(n1, tot)
    return sum(pr(x) for x in range(lo, hi + 1) if pr(x) <= p_obs + 1e-12)


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


# ---------- 문항별 결과 읽기 ----------
def load_run(path):
    rows = [json.loads(l) for l in open(path)]
    rows.sort(key=lambda r: r["doc_id"])
    return rows


def aime_files():
    out = {}
    for f in sorted(glob.glob(os.path.join(DATA, "**", "samples_aime24_nofigures*.jsonl"), recursive=True)):
        rel = os.path.relpath(f, DATA)
        d = rel.split(os.sep)[0]
        ts = os.path.basename(f).split("_")[-1].replace(".jsonl", "")
        out.setdefault(d, []).append((ts, f))
    return out


FILES = aime_files()
RUNS = {}  # 이름 -> dict(vec, rows)
for d, lst in FILES.items():
    for ts, f in lst:
        name = d if len(lst) == 1 else f"{d}@{ts[:16]}"
        rows = load_run(f)
        RUNS[name] = {"file": os.path.relpath(f, ROOT), "rows": rows, "vec": np.array([int(r["exact_match"]) for r in rows])}

# 같은 문항 순서인지(doc_hash) 확인
ref = RUNS["nottc"]["rows"]
hash_mismatch = []
for n, r in RUNS.items():
    if len(r["rows"]) != 30 or any(a["doc_hash"] != b["doc_hash"] for a, b in zip(ref, r["rows"])):
        hash_mismatch.append(n)
OUT["alignment"] = {"n_runs": len(RUNS), "doc_hash_mismatch": hash_mismatch}

# exact_match 표시 재검산: extracted_answers[0]의 정수 일치
def recheck(rows):
    bad = 0
    for r in rows:
        gt = str(int(r["target"])) if str(r["target"]).isdigit() else str(r["target"])
        ea = r["extracted_answers"][0] if r["extracted_answers"] else ""
        ea = str(ea).strip()
        if ea.isdigit():
            ea = str(int(ea))
        bad += int((ea == gt) != bool(r["exact_match"]))
    return bad
OUT["exact_match_flag_mismatch"] = {n: recheck(r["rows"]) for n, r in RUNS.items() if recheck(r["rows"])}


def acc(name):
    v = RUNS[name]["vec"]
    return int(v.sum())


def row(name, base=None):
    k = acc(name)
    lo, hi = wilson(k, 30)
    o = {"k": k, "acc": round(100 * k / 30, 1), "wilson95": [round(100 * lo, 1), round(100 * hi, 1)]}
    if base:
        n01, n10, p = mcnemar(RUNS[base]["vec"], RUNS[name]["vec"])
        lo2, hi2 = paired_boot_ci(RUNS[base]["vec"], RUNS[name]["vec"])
        o.update({"vs": base, "fixed": n01, "broken": n10, "mcnemar_p": round(p, 4), "diff_boot95": [round(100 * lo2, 1), round(100 * hi2, 1)]})
    return o


# ---------- 1. 예산 상한(조기 종료) 곡선과 Wait 곡선 ----------
BASE = "nottc"
cap_names = ["forcing500", "forcing1k", "forcing2k", "forcing4k", "forcing8k", "forcing16k", "forcing32k", "forcingauto", BASE]
wait_names = ["forcingauto"] + [f"forcingignore{i}wait" for i in range(1, 9)]
OUT["cap_curve"] = {n: row(n, BASE) for n in cap_names if n in RUNS}
OUT["wait_curve"] = {n: row(n, BASE) for n in wait_names if n in RUNS}

# 동일 설정 재실행 일치(결정성)
same = {}
for a, b in [("forcing16k", "forcing32k"), ("forcing32k", "forcingauto"), ("forcingauto", BASE),
             ("forcingignore1alternatively@2025-01-20T09-08", "forcingignore1alternatively@2025-01-20T16-35"),
             ("promptstep128@2025-01-20T08-45", "promptstep128@2025-01-21T00-32")]:
    if a in RUNS and b in RUNS:
        same[f"{a} vs {b}"] = {"identical_vectors": bool((RUNS[a]["vec"] == RUNS[b]["vec"]).all()),
                               "identical_text": all(x["filtered_resps"] == y["filtered_resps"] for x, y in zip(RUNS[a]["rows"], RUNS[b]["rows"]))}
OUT["determinism_pairs"] = same

# 같은 'Wait' 설정인데 aime24_figures 와 nofigures 가 다른 정도(결과 json)
fig = {}
for f in sorted(glob.glob(os.path.join(DATA, "*", "*", "results_*.json"))):
    r = json.load(open(f))
    res = r["results"]
    if "aime24_figures" in res and "aime24_nofigures" in res:
        d = f.split(os.sep)[-3]
        fig[d + "@" + os.path.basename(f)[8:24]] = [round(100 * res["aime24_figures"]["exact_match,none"], 1), round(100 * res["aime24_nofigures"]["exact_match,none"], 1)]
OUT["figures_vs_nofigures"] = fig
dif = [v[1] - v[0] for k, v in fig.items() if k.split("@")[0].startswith(("forcing", "nottc", "1k", "59k"))]
OUT["figures_vs_nofigures_summary"] = {"n_runs": len(dif), "mean_nofig_minus_fig": round(float(np.mean(dif)), 2), "min": min(dif), "max": max(dif)}

# 문항 x 실행 행렬, 순열 검정(행 안 열 라벨 교환)
cols = ["forcingauto"] + [f"forcingignore{i}wait" for i in range(1, 9)]
M = np.stack([RUNS[c]["vec"] for c in cols], axis=1)  # 30 x 9
rng = np.random.default_rng(0)
nperm = 20000
accs_obs = M.mean(axis=0)
T_max = accs_obs[1:].max() - accs_obs[0]
T_mean = accs_obs[1:].mean() - accs_obs[0]
kk = np.arange(9)
def slope(a):
    return np.polyfit(kk, a, 1)[0]
T_slope = slope(accs_obs)
cnt_max = cnt_mean = cnt_slope = 0
batch = 2000
for _ in range(nperm // batch):
    r = rng.random((batch, 30, 9))
    idx = np.argsort(r, axis=2)
    P = np.take_along_axis(np.broadcast_to(M, (batch, 30, 9)), idx, axis=2)
    a = P.mean(axis=1)  # batch x 9
    cnt_max += int(((a[:, 1:].max(axis=1) - a[:, 0]) >= T_max - 1e-12).sum())
    cnt_mean += int(((a[:, 1:].mean(axis=1) - a[:, 0]) >= T_mean - 1e-12).sum())
    xc = kk - kk.mean()
    sl = (a * xc).sum(axis=1) / (xc ** 2).sum()
    cnt_slope += int((sl >= T_slope - 1e-12).sum())
OUT["wait_permutation"] = {
    "cols": cols, "acc_per_col_k": [int(x) for x in M.sum(axis=0)],
    "T_max_minus_base_points": round(100 * T_max, 2), "p_max": cnt_max / nperm,
    "T_mean_minus_base_points": round(100 * T_mean, 2), "p_mean": cnt_mean / nperm,
    "slope_points_per_wait": round(100 * T_slope, 3), "p_slope": cnt_slope / nperm,
    "n_perm": nperm, "note": "귀무: 같은 문항의 9개 실행 결과가 교환 가능(Wait 횟수가 결과를 바꾸지 않음). 행마다 독립 순열."}

# 문항별 안정/뒤집힘
rowsum = M.sum(axis=1)
OUT["wait_question_stability"] = {"always_correct": int((rowsum == 9).sum()), "always_wrong": int((rowsum == 0).sum()),
                                  "flipping": int(((rowsum > 0) & (rowsum < 9)).sum()),
                                  "flip_question_doc_ids": [int(i) for i in np.where((rowsum > 0) & (rowsum < 9))[0]],
                                  "correct_counts_of_flippers": {int(i): int(rowsum[i]) for i in np.where((rowsum > 0) & (rowsum < 9))[0]}}

# 최고 지점 선택 편향: 8개 Wait 중 최고 vs 기준을 같은 순열 귀무에서
OUT["wait_best_k"] = {"best_col": cols[int(np.argmax(accs_obs[1:])) + 1], "best_k": int(M.sum(axis=0)[1:].max()), "base_k": int(M.sum(axis=0)[0])}

# Wait 문자열 비교(Table 4): 2x
t4 = {}
for n in ["forcingignore2", "forcingignore2alternatively", "forcingignore2hmm", "forcingignore2wait"]:
    t4[n] = row(n, "forcingauto")
OUT["table4_strings_2x"] = t4
t4b = {n: row(n, "forcingauto") for n in sorted(RUNS) if n.startswith("forcingignore1")}
OUT["strings_1x"] = t4b

# ---------- 2. 데이터 절제(Table 2) ----------
abl = {"1K-random": "1krandom", "1K-diverse": "1kdiverse", "1K-longest": "1klongest", "59K-full": "59k"}
paper_ci = {"1K-random": ([-26.7, -3.3], [-4.8, 0.0], [-12.6, 2.5]), "1K-diverse": ([-40.0, -10.0], [-4.0, 0.2], [-10.1, 5.1]),
            "1K-longest": ([-36.7, 0.0], [-5.0, -0.2], [-5.1, 10.1]), "59K-full": ([-13.3, 20.0], [-2.6, 2.2], [-6.6, 8.6])}
paper_acc = {"1K-random": (36.7, 90.6, 52.0), "1K-diverse": (26.7, 91.2, 54.6), "1K-longest": (33.3, 90.4, 59.6), "59K-full": (53.3, 92.8, 58.1), "s1K": (50.0, 93.0, 57.6)}
perq = json.load(open(os.path.join(ROOT, "analysis", "ablation_perq.json")))
s1k = {"aime": RUNS["forcing32k"]["vec"], "math500": np.array(perq["s1K(forcing32k)"]["math500"]), "gpqa": np.array(perq["s1K(forcing32k)"]["gpqa"])}
tab2 = {}
all_p = []
keys = []
for lab, d in abl.items():
    # 같은 문항 순서 확인: AIME는 doc_hash, MATH·GPQA는 doc_id 순(길이 일치만 확인)
    v = {"aime": RUNS[d]["vec"], "math500": np.array(perq[lab]["math500"]), "gpqa": np.array(perq[lab]["gpqa"])}
    ent = {}
    for t in ["aime", "math500", "gpqa"]:
        n01, n10, p = mcnemar(s1k[t], v[t])
        lo, hi = paired_boot_ci(s1k[t], v[t], seed=0)
        diff = 100 * (v[t].mean() - s1k[t].mean())
        ent[t] = {"k": int(v[t].sum()), "n": len(v[t]), "acc": round(100 * v[t].mean(), 1), "diff_points": round(diff, 1),
                  "better_than_s1K": n01, "worse_than_s1K": n10, "mcnemar_p": round(p, 4),
                  "boot95_ours": [round(100 * lo, 1), round(100 * hi, 1)]}
        all_p.append(p); keys.append((lab, t))
    ent["paper_ci_aime_math_gpqa"] = paper_ci[lab]
    tab2[lab] = ent
adj = holm(all_p)
for (lab, t), a in zip(keys, adj):
    tab2[lab][t]["holm_p_12"] = round(a, 4)
tab2["s1K"] = {t: {"k": int(s1k[t].sum()), "n": len(s1k[t]), "acc": round(100 * s1k[t].mean(), 1)} for t in s1k}
tab2["s1K"]["note"] = "forcing32k(= max_tokens_thinking auto) 실행. 논문 표 2의 s1K 행은 50.0/93.0/57.6, 공개 파일은 AIME 50.0, MATH 93.0, GPQA 57.1(113/198)."
OUT["table2_ablation"] = tab2
# 절대차 평균 대 상대차
rel = [(paper_acc[k][0] - 50.0) for k in ["1K-random", "1K-diverse", "1K-longest"]]
relp = [(paper_acc[k][0] - 50.0) / 50.0 * 100 for k in ["1K-random", "1K-diverse", "1K-longest"]]
OUT["intro_minus30_check"] = {"abs_diffs_points": rel, "mean_abs_points": round(float(np.mean(rel)), 2), "rel_percent": [round(x, 1) for x in relp], "mean_rel_percent": round(float(np.mean(relp)), 1),
                              "rel_of_mean_acc_percent": round((np.mean([36.7, 26.7, 33.3]) - 50) / 50 * 100, 1)}

# 같은 1K 부분집합 간 비교: 1K-random vs 1K-longest vs 1K-diverse 서로(AIME) - 세 변형 사이도 구분되는지
pair = {}
for a, b in itertools.combinations(["1K-random", "1K-diverse", "1K-longest"], 2):
    va, vb = RUNS[abl[a]]["vec"], RUNS[abl[b]]["vec"]
    n01, n10, p = mcnemar(va, vb)
    pair[f"{a} vs {b}"] = {"b_better": n01, "a_better": n10, "p": round(p, 3)}
OUT["ablation_pairs_aime"] = pair

# ---------- 3. 거부 표집(Fig 6) ----------
rs = ["rejection_sample3500", "rejection_sample4k", "rejection_sample5k", "rejection_sample6k", "rejection_sample8k", "rejection_sample16k"]
rs_lim = [3500, 4000, 5000, 6000, 8000, 16000]
rs_nofig = [acc(n) for n in rs]
rs_fig = []
for n in rs:
    f = glob.glob(os.path.join(DATA, n, "*", "results_*.json"))[0]
    r = json.load(open(f))
    rs_fig.append(round(r["results"]["aime24_figures"]["exact_match,none"] * 30))
OUT["rejection_sampling"] = {
    "limits": rs_lim, "k_nofigures": rs_nofig, "k_figures": rs_fig,
    "spearman_nofig": spearman(rs_lim, rs_nofig), "spearman_fig": spearman(rs_lim, rs_fig),
    "fisher_3500_vs_16000_nofig_p": round(fisher_two_sided(rs_nofig[0], 30, rs_nofig[-1], 30), 3),
    "fisher_3500_vs_16000_fig_p": round(fisher_two_sided(rs_fig[0], 30, rs_fig[-1], 30), 3),
    "paper_fig6_triesper_sample": [655, 97, 8, 3, 2, 1], "note": "논문 그림 6 캡션은 평균 시도 수 6개 값을 5개 한계에 대응시켜 적었다(3500,4000,5000,8000,16000 5개 대 6개 값)"}
# 회귀 기울기 (정확도 점/1000토큰 한계)
x = np.array(rs_lim) / 1000
yv = np.array(rs_nofig) / 30 * 100
OUT["rejection_sampling"]["ols_slope_points_per_1000_limit_nofig"] = round(float(np.polyfit(x, yv, 1)[0]), 2)
# 문항 부트스트랩 기울기 CI (실행 간 독립이므로 문항 재표집은 근사: 각 실행에서 문항 독립 재표집)
rng = np.random.default_rng(1)
vecs = [RUNS[n]["vec"] for n in rs]
sl = []
for _ in range(4000):
    ys = [v[rng.integers(0, 30, 30)].mean() * 100 for v in vecs]
    sl.append(np.polyfit(x, ys, 1)[0])
OUT["rejection_sampling"]["slope_boot95_points_per_1000"] = [round(float(np.percentile(sl, 2.5)), 2), round(float(np.percentile(sl, 97.5)), 2)]

# ---------- 4. 프롬프트 기반 제어(Table 12-14)와 논문 표 대조 ----------
paper12_noint = {"prompttoken1k": 26.7, "prompttoken2k": 30.0, "prompttoken4k": 33.3, "prompttoken8k": 33.3, "prompttoken16k": 40.0}
paper12_force = {"prompttoken1kforcing": 3.3, "prompttoken2kforcing": 30.0, "prompttoken4kforcing": 33.3, "prompttoken8kforcing": 33.3, "prompttoken16kforcing": 40.0}
paper13_noint = {"promptstep16": 33.3, "promptstep32": 23.3, "promptstep64": 33.3, "promptstep128": 36.7, "promptstep256": 33.3}
paper13_force = {"promptstep16forcing": 23.3, "promptstep32forcing": 23.3, "promptstep64forcing": 33.3, "promptstep128forcing": 36.7, "promptstep256forcing": 33.3}
paper14 = {"promptshort": 30.0, "promptlong": 36.7, BASE: 50.0}
chk = {}
for grp in [paper12_noint, paper12_force, paper13_noint, paper13_force, paper14]:
    for n, v in grp.items():
        names = [m for m in RUNS if m == n or m.startswith(n + "@")]
        got = [round(100 * RUNS[m]["vec"].mean(), 1) for m in names]
        chk[n] = {"paper": v, "files": got, "match": all(abs(g - v) < 0.06 for g in got)}
OUT["tables12_14_vs_files"] = chk

# 길이 대리량(문자 수): 논문의 평균 사고 토큰(표 12-14)으로 문자/토큰 비를 잡아 대리량이 일정한지 본다.
def think_chars(rows):
    out = []
    for r in rows:
        t = r["filtered_resps"][0] if isinstance(r["filtered_resps"][0], str) else r["filtered_resps"][0][0]
        t = t.split("<|im_start|>answer")[0]
        out.append(len(t))
    return np.array(out)
paper_tok = {"prompttoken1k": 7939, "prompttoken2k": 7158, "prompttoken4k": 8263, "prompttoken8k": 7108, "prompttoken16k": 7500,
             "promptstep16": 7252, "promptstep32": 6277, "promptstep64": 5396, "promptstep128": 5552, "promptstep256": 7551,
             "promptshort": 8033, "promptlong": 9651, BASE: 6109}
ratios = {}
for n, t in paper_tok.items():
    names = [m for m in RUNS if m == n or m.startswith(n + "@")]
    c = think_chars(RUNS[names[0]]["rows"]).mean()
    ratios[n] = {"mean_chars": round(float(c), 0), "paper_tokens": t, "chars_per_token": round(float(c / t), 2)}
OUT["chars_per_token_calibration"] = ratios
cpt = [v["chars_per_token"] for v in ratios.values()]
OUT["chars_per_token_summary"] = {"min": min(cpt), "max": max(cpt), "median": float(np.median(cpt))}

# Table 3: Scaling 재계산(논문 표 12, 13의 점으로)
def scaling(pts):
    s = []
    for (a, fa), (b, fb) in itertools.combinations(sorted(pts), 2):
        if b > a:
            s.append((fb - fa) / ((b - a) / 1000.0))
    return sum(s) / len(s)
t12 = {"TCC": ([7939, 7158, 8263, 7108, 7500], [26.7, 30.0, 33.3, 33.3, 40.0], -24),
       "TCC+BF": ([1024, 2048, 4031, 5664, 6330], [3.3, 30.0, 33.3, 33.3, 40.0], 13),
       "SCC": ([7252, 6277, 5396, 5552, 7551], [33.3, 23.3, 33.3, 36.7, 33.3], 3),
       "SCC+BF": ([1517, 2963, 4636, 5409, 7551], [23.3, 23.3, 33.3, 36.7, 33.3], 6)}
sc = {}
for k, (xs, ys, paper) in t12.items():
    ours = scaling(list(zip(xs, ys)))
    sc[k] = {"ours_pts_per_1000tok_allpairs_mean": round(ours, 2), "paper_table3": paper, "ratio_paper_over_ours": round(paper / ours, 2) if ours else None}
OUT["table3_scaling_recompute"] = sc

# 평균 정확도 ~ 표본 크기에 따른 폭
OUT["wilson_n30"] = {str(k): [round(100 * x, 1) for x in wilson(k, 30)] for k in [12, 13, 14, 15, 16, 17, 18, 20]}

# 최고값 선택 규칙: 논문 표 1 s1-32B 행(56.7/93.0/59.6)이 표 5 Wait 1x/2x/4x 열별 최댓값인지
tab5 = {"w/o BF": (50.0, 92.6, 56.6), "1x": (53.3, 92.8, 59.6), "2x": (53.3, 93.0, 59.6), "4x": (56.7, 92.2, 58.6)}
colmax = tuple(max(v[i] for k, v in tab5.items() if k != "w/o BF") for i in range(3))
OUT["table1_row_vs_table5"] = {"table1_s1_32B": (56.7, 93.0, 59.6), "colmax_over_1x_2x_4x": colmax, "match": colmax == (56.7, 93.0, 59.6),
                               "which_row_each_col": {"AIME": "4x", "MATH500": "2x", "GPQA": "1x 또는 2x"}}

# 열별 최댓값이 아닌 단일 설정의 값(공개 결과 파일로): 1x/2x/4x/6x 각각 세 벤치
single = {}
for n in ["forcingignore1wait", "forcingignore2wait", "forcingignore3wait", "forcingignore4wait", "forcingignore5wait", "forcingignore6wait"]:
    f = glob.glob(os.path.join(DATA, n, "*", "results_*.json"))[0]
    r = json.load(open(f))["results"]
    single[n] = [round(100 * r["aime24_nofigures"]["exact_match,none"], 1), round(100 * r["openai_math"]["exact_match,none"], 1), round(100 * r["gpqa_diamond_openai"]["exact_match,none"], 1)]
OUT["single_setting_rows"] = single

# ---------- 5. s1.1 ----------
s11 = {}
for n in ["s1.1nottc", "s1.1forcingauto", "s1.1forcingignore1wait", "s1.1forcingignore2wait", "s1.1forcingignore3wait", "s1.1forcingignore4wait", "s1.1forcingignore5wait", "s1.1forcingignore6wait"]:
    s11[n] = row(n, "s1.1nottc") if n != "s1.1nottc" else row(n)
OUT["s11_aime24"] = s11
aime25 = {}
for f in sorted(glob.glob(os.path.join(DATA, "s1.1*", "*", "results_*.json"))):
    r = json.load(open(f))
    if "aime25_nofigures" in r["results"]:
        aime25[f.split(os.sep)[-3] + "@" + os.path.basename(f)[8:27]] = round(100 * r["results"]["aime25_nofigures"]["exact_match,none"], 1)
OUT["s11_aime25_from_results_json"] = {"files": aime25, "paper_table5_s1.1_aime25": {"w/o BF": 50.0, "Wait 1x": 50.0, "Wait 2x": 50.0}}

# ---------- 6. 논문 속 산술 ----------
t6 = [109, 98, 75, 43, 41, 32, 32, 28, 28, 24, 23, 22, 22, 20, 19, 19, 19, 18, 18, 18, 17, 17, 16]
t6tok = [560.2, 522.5, 384.7, 234.8, 120.9, 170.2, 127.9, 150.1, 155.5, 132.5, 95.8, 100.0, 128.3, 114.6, 109.9, 103.6, 74.2, 89.6, 34.2, 76.5, 96.3, 90.4, 37.7]
OUT["table6"] = {"listed_domains": len(t6), "listed_questions_sum": sum(t6), "remaining27": 242, "total_questions": sum(t6) + 242,
                 "domains_total_by_rows": len(t6) + 27, "paper_total_domains_row": 51, "paper_text_domains": 50,
                 "tokens_listed_sum_K": round(sum(t6tok), 1), "tokens_total_K": round(sum(t6tok) + 982.2, 1), "paper_total_tokens": "4.7M"}
t7 = [("NuminaMATH", 30660, 4.1), ("MATH", 11999, 2.9), ("OlympicArena", 4250, 3.2), ("OmniMath", 4238, 4.4), ("AGIEval", 2385, 1.2), ("xword", 999, 0.7),
      ("OlympiadBench", 896, 3.9), ("AIME", 890, 4.7), ("TheoremQA", 747, 2.1), ("USACO", 519, 3.6), ("JEEBench", 515, 2.9), ("GPQA", 348, 2.9), ("SciEval", 227, 0.7),
      ("s1-prob", 182, 4.0), ("LiveCodeBench", 151, 3.5), ("s1-teasers", 23, 4.1)]
n7 = sum(x[1] for x in t7)
w7 = sum(x[1] * x[2] for x in t7) / n7
OUT["table7"] = {"n_sources_listed": len(t7), "sum_samples": n7, "paper_total": 59029, "weighted_avg_thinking_K": round(w7, 2), "paper_avg_K": 3.6,
                 "paper_text_sources": 16}
OUT["filter_chain"] = {"pool": 59029, "after_api_errors": 54116, "after_format": 51581, "after_difficulty": 24496, "dropped": [59029 - 54116, 54116 - 51581, 51581 - 24496],
                       "note": "논문 2.2절. 난이도 단계에서 51,581 -> 24,496 (53% 제거)."}
OUT["training_arith"] = {"epochs": 5, "samples": 1000, "batch": 16, "steps_per_epoch": math.ceil(1000 / 16), "total_steps": 5 * math.ceil(1000 / 16), "paper_steps": 315,
                         "warmup_5pct_steps": round(0.05 * 315, 2), "paper_warmup": 16, "decay_steps": 315 - 16,
                         "gpu_hours_26min_16gpu": round(26 / 60 * 16, 2), "paper_gpu_hours": 7, "paper_59k_gpu_hours": 394, "ratio_59k_over_1k": round(394 / 7, 1),
                         "token_ratio_59K_over_1K": round(59029 * 3.6 / (1000 * 4.7), 1), "sample_ratio": 59.0,
                         "repo_sft_sh_train_runtime_s": 5268.84, "repo_train_samples_per_second": 0.949, "repo_runtime_min": round(5268.84 / 60, 1)}
# 4.2절 "27%" 와 Table 1
OUT["claim_27pct"] = {"s1_aime": 56.7, "o1_preview_aime": 44.6, "abs_points": round(56.7 - 44.6, 1), "relative_percent": round((56.7 / 44.6 - 1) * 100, 1),
                      "s1_math": 93.0, "o1_preview_math": 85.5, "math_rel_percent": round((93.0 / 85.5 - 1) * 100, 1), "math_abs_points": 7.5,
                      "o1_preview_aime_times_30": round(0.446 * 30, 2), "s1_aime_k": 17, "s1_no_BF_k": 15,
                      "o1_preview_gpqa": 73.3, "s1_gpqa": 59.6, "gpqa_gap_points": round(73.3 - 59.6, 1)}
OUT["baseline_inconsistency_table1_vs_table5"] = {"r1-distill-32B_AIME24": {"table1": 72.6, "table5": 58.3, "gap_points": round(72.6 - 58.3, 1)},
                                                  "QwQ-32B_AIME24": {"table1": 50.0, "table5": 46.7, "gap_points": round(50.0 - 46.7, 1)},
                                                  "r1_MATH500_table5_typo": "07.3 (97.3로 읽힘)"}

# Wilson 구간(헤드라인)
heads = {"s1-32B AIME24 17/30": wilson(17, 30), "s1 no-BF AIME24 15/30": wilson(15, 30), "o1-preview AIME24 44.6%(평균값, 정수 아님)": None,
         "s1 MATH500 465/500": wilson(465, 500), "s1 GPQA 113/198": wilson(113, 198)}
OUT["headline_wilson"] = {k: ([round(100 * x, 1) for x in v] if v else None) for k, v in heads.items()}
# 두 비율의 비짝 비교: 56.7(17/30) vs 44.6(약 13.4/30)
OUT["vs_o1_preview_fisher_aime_p"] = round(fisher_two_sided(17, 30, 13, 30), 3)


# ---------- 7. Wait가 답을 바꾸는 방식, 길이 대리량 ----------
def final_answers(name):
    out = []
    for r in RUNS[name]["rows"]:
        ea = r["extracted_answers"][0] if r["extracted_answers"] else ""
        out.append(str(ea).strip())
    return out
base_ans = final_answers("forcingauto")
tgt = [str(int(r["target"])) for r in RUNS["forcingauto"]["rows"]]
trans = {}
for i in range(1, 9):
    n = f"forcingignore{i}wait"
    a = final_answers(n)
    v0, v1 = RUNS["forcingauto"]["vec"], RUNS[n]["vec"]
    changed = [j for j in range(30) if a[j] != base_ans[j]]
    trans[n] = {"answer_changed": len(changed),
                "wrong_to_right": int(((v0 == 0) & (v1 == 1)).sum()), "right_to_wrong": int(((v0 == 1) & (v1 == 0)).sum()),
                "wrong_to_other_wrong": int(sum(1 for j in changed if v0[j] == 0 and v1[j] == 0)),
                "right_kept_same_answer": int(sum(1 for j in range(30) if v0[j] == 1 and v1[j] == 1 and a[j] == base_ans[j]))}
OUT["wait_transitions"] = trans
# 길이 대리량: 중앙 비 2.65 문자/토큰(표 12-14 보정, 범위 2.3-3.0)
cpt0 = 2.65
lens = {}
for n in ["nottc", "forcingauto"] + [f"forcingignore{i}wait" for i in range(1, 9)]:
    c = think_chars(RUNS[n]["rows"])
    lens[n] = {"mean_chars": round(float(c.mean()), 0), "est_tokens_at_2.65": round(float(c.mean() / cpt0), 0),
               "est_tokens_range_2.3_3.0": [round(float(c.mean() / 3.0), 0), round(float(c.mean() / 2.3), 0)]}
OUT["wait_length_proxy"] = lens
# 상한 곡선의 길이 대리량
cl = {}
for n in ["forcing500", "forcing1k", "forcing2k", "forcing4k", "forcing8k", "forcing16k", "forcing32k"]:
    c = think_chars(RUNS[n]["rows"])
    cl[n] = {"mean_chars": round(float(c.mean()), 0), "est_tokens_at_2.65": round(float(c.mean() / cpt0), 0)}
OUT["cap_length_proxy"] = cl
# 뒤집히는 두 문항
flip = {}
for j in OUT["wait_question_stability"]["flip_question_doc_ids"]:
    r = RUNS["forcingauto"]["rows"][j]
    flip[str(j)] = {"aime_id": r["doc"].get("id"), "target": r["target"], "problem_head": r["doc"]["problem"][:140],
                    "correct_by_run": {c: int(RUNS[c]["vec"][j]) for c in cols},
                    "answers_by_run": {c: final_answers(c)[j] for c in cols}}
OUT["flip_questions"] = flip


# ---------- 8. Wait 횟수별 세 벤치마크(결과 json) ----------
def res_json(dirname):
    f = sorted(glob.glob(os.path.join(DATA, dirname, "*", "results_*.json")))[0]
    r = json.load(open(f))["results"]
    return [round(100 * r["aime24_nofigures"]["exact_match,none"], 1), round(100 * r["openai_math"]["exact_match,none"], 1), round(100 * r["gpqa_diamond_openai"]["exact_match,none"], 1)]
wt = {"0 (nottc)": res_json("nottc"), "0 (cap auto)": res_json("forcingauto")}
for i in range(1, 9):
    wt[f"{i}x Wait"] = res_json(f"forcingignore{i}wait")
OUT["wait_count_three_benchmarks"] = wt
xs = list(range(0, 9))
ys_math = [wt["0 (cap auto)"][1]] + [wt[f"{i}x Wait"][1] for i in range(1, 9)]
ys_gpqa = [wt["0 (cap auto)"][2]] + [wt[f"{i}x Wait"][2] for i in range(1, 9)]
ys_aime = [wt["0 (cap auto)"][0]] + [wt[f"{i}x Wait"][0] for i in range(1, 9)]
OUT["wait_trends"] = {"spearman_aime": spearman(xs, ys_aime), "spearman_math": spearman(xs, ys_math), "spearman_gpqa": spearman(xs, ys_gpqa),
                      "math_range": [min(ys_math), max(ys_math)], "gpqa_range": [min(ys_gpqa), max(ys_gpqa)],
                      "math_wilson_n500_for_93.0": [round(100 * x, 1) for x in wilson(465, 500)], "gpqa_k_per_pct": "198문항, 1문항 = 0.505점"}
# 최대치 선택: 1x/2x/4x 중 열별 최댓값과 단일 설정 최고(평균 순위)의 차
OUT["table1_mixing_gain_over_best_single_setting"] = {
    "best_single_by_AIME": ["4x", wt["4x Wait"]], "table1_row": [56.7, 93.0, 59.6],
    "mixing_gain_points": [round(56.7 - wt["4x Wait"][0], 1), round(93.0 - wt["4x Wait"][1], 1), round(59.6 - wt["4x Wait"][2], 1)]}


# ---------- 9. aime24_figures 판(그림 포함 프롬프트)으로 같은 곡선 ----------
def res_fig(dirname):
    f = sorted(glob.glob(os.path.join(DATA, dirname, "*", "results_*.json")))[0]
    r = json.load(open(f))["results"]
    return round(100 * r["aime24_figures"]["exact_match,none"], 1)
figc = {"nottc": res_fig("nottc"), "forcingauto": res_fig("forcingauto")}
for i in range(1, 9):
    figc[f"{i}x Wait"] = res_fig(f"forcingignore{i}wait")
OUT["wait_curve_figures_variant"] = {"values": figc, "max_gain_over_forcingauto_points": round(max(v for k, v in figc.items() if "Wait" in k) - figc["forcingauto"], 1),
                                     "nofigures_max_gain_points": round(100 * T_max, 1)}


# ---------- 10. AIME 2025 (공개 결과 파일: s1 2개, s1.1 4개) ----------
def load25(dirname):
    f = glob.glob(os.path.join(DATA, dirname, "*", "samples_aime25_nofigures*.jsonl"))[0]
    rows = sorted((json.loads(l) for l in open(f)), key=lambda r: r["doc_id"])
    return np.array([int(r["exact_match"]) for r in rows])
a25 = {n: load25(n) for n in ["s1forcingauto", "s1forcingignore1wait", "s1.1nottc", "s1.1forcingautobf16", "s1.1forcingignore1wait", "s1.1forcingignore2wait"]}
o25 = {}
for n, v in a25.items():
    o25[n] = {"k": int(v.sum()), "n": len(v), "acc": round(100 * v.mean(), 1)}
for base, others in [("s1forcingauto", ["s1forcingignore1wait"]), ("s1.1nottc", ["s1.1forcingautobf16", "s1.1forcingignore1wait", "s1.1forcingignore2wait"])]:
    for o in others:
        n01, n10, p = mcnemar(a25[base], a25[o])
        o25[o].update({"vs": base, "fixed": n01, "broken": n10, "mcnemar_p": round(p, 3)})
o25["paper_table5_s1_aime25"] = {"w/o BF": 26.7, "Wait 1x": 30.0, "Wait 2x": 33.3, "Wait 4x": 36.7}
o25["paper_table5_s1.1_aime25"] = {"w/o BF": 50.0, "Wait 1x": 50.0, "Wait 2x": 50.0}
OUT["aime25_public_files"] = o25

json.dump(OUT, open(os.path.join(ROOT, "analysis", "recompute_results.json"), "w"), ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print("saved", len(OUT), "keys")
