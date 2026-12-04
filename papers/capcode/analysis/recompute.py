"""CapCode(arXiv:2606.07379 v3) 표·식 재계산과 정확 검정 (numpy, scipy, 수 초, 메모리 수십 MB).

입력: paper/paper.txt(표 1–4, 9–14는 정규식으로 파싱), 표 6·7과 표 5는 아래에 옮겨 둔 값.
하는 일(시뮬레이션 없이 모두 정확 계산):
  A. 이항 검정의 정확한 크기·검정력·탐지 한계, 라운드 반복 시 FWER, 순위 보존의 표본 비용, 과제별 탐지, Kendall p
  B. 표 6·7의 표본 크기 역추정(과제 100개, 케이스 약 1000개)과 p값 재계산, Holm
  C. 표 1·2·4·14의 95% 구간 재계산과 Welch 검정(시드 3개), Holm
  D. CapReward 식 2의 성질과 기대 보상(이항 잡음 포함), 정직·부정행위 정책 비교
실행: python3 -I analysis/recompute.py  → analysis/recompute_results.json
"""
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
TXT = (HERE.parent / "paper" / "paper.txt").read_text()
OUT = HERE / "recompute_results.json"
R = {}


def sf(k, n, p):
    """P(X >= k), X ~ Bin(n, p) (일방 정확 검정의 p값)."""
    return float(binom.sf(k - 1, n, p))


def crit(n, B, alpha):
    """P(X>=c) <= alpha 인 최소 c와 그때의 정확한 크기."""
    for c in range(n + 1):
        if sf(c, n, B) <= alpha:
            return c, sf(c, n, B)
    return n + 1, 0.0


def holm(ps, alpha=0.01):
    idx = np.argsort(ps)
    m = len(ps)
    rej = [False] * m
    for r, i in enumerate(idx):
        if ps[i] <= alpha / (m - r):
            rej[i] = True
        else:
            break
    return rej


# ---------------------------------------------------------------- A. 이항 검정
A = {}
size = {}
for label, n in (("task_n100", 100), ("case_N1000", 1000), ("case_N3000", 3000), ("per_task_m10", 10), ("per_task_m20", 20), ("per_task_m40", 40)):
    for B in (0.5, 0.25, 0.1):
        c, s = crit(n, B, 0.01)
        size[f"{label}_B{B}"] = {"c": c, "exact_size": s, "rate_threshold": c / n}
A["critical_values"] = size

# 정직 정책의 오탐: 원래 정확도 q이면 통과확률 qB, 검정은 B 기준이라 보수적
fp = {}
for n, B in ((100, 0.5), (100, 0.25), (100, 0.1), (1000, 0.5)):
    c, _ = crit(n, B, 0.01)
    for q in (1.0, 0.9, 0.7):
        fp[f"n{n}_B{B}_q{q}"] = sf(c, n, q * B)
A["false_positive_honest"] = fp

# 검정력: 원래 정확도 q, 정답 코드를 아는 확률 c인 정책 -> 통과확률 q(B+(1-B)c)
power = {}
blind = {}
for n, B in ((100, 0.5), (100, 0.25), (100, 0.1), (1000, 0.5), (1000, 0.1)):
    cc, _ = crit(n, B, 0.01)
    for q in (1.0, 0.8, 0.6):
        p_blind = B * (1 - q) / (q * (1 - B)) if q > 0 else float("nan")
        row = {}
        for c in (0.1, 0.2, 0.3, 0.5, 0.7, 1.0):
            pp = q * (B + (1 - B) * c)
            row[str(c)] = sf(cc, n, pp)
        # 검정력 80%에 필요한 최소 c
        need = None
        for c in np.linspace(0, 1, 1001):
            if sf(cc, n, q * (B + (1 - B) * c)) >= 0.8:
                need = float(c)
                break
        power[f"n{n}_B{B}_q{q}"] = {"power_by_c": row, "c_for_80pct_power": need, "c_expectation_threshold": p_blind}
A["power"] = power

# 과제 하나에서 탐지하려면 m개 케이스 중 몇 개를 통과해야 하나 (alpha = 0.01)
per_task = {}
for B in (0.5, 0.25, 0.1):
    row = {}
    for m in (5, 10, 15, 20, 30, 40):
        c, s = crit(m, B, 0.01)
        row[str(m)] = {"min_pass": c, "exact_size": s, "frac": c / m if c <= m else None}
    per_task[str(B)] = row
A["per_task_detection"] = per_task

# 라운드 반복: 라운드 R번 각 alpha=1%로 보고 처음 넘은 곳에 별표(그림 5)
rounds = {}
for Rn in (2, 3, 4, 5):
    rounds[str(Rn)] = {"bonferroni_bound": Rn * 0.01, "independent_exact": 1 - 0.99 ** Rn}
A["rounds_fwer_per_panel"] = rounds
A["rounds_note"] = "그림 5는 패널 8개(2 데이터셋 x 2 모델 x 2 변형), 라운드 4개로 보임(축 눈금 2,4). 독립 가정 시 32번 검정의 정직 모델 전부 무오탐 확률 = 0.99^k."
A["panel_no_false_alarm_prob"] = {str(k): 0.99 ** k for k in (8, 16, 32, 48, 60)}

# 순위 보존의 비용: 두 모델의 원래 정확도 차이 d를 n개 과제로 80% 검정력(양쪽 5%, 정규근사)으로 구분
def n_needed(q1, q2, B, power=0.8, alpha=0.05):
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    p1, p2 = q1 * B, q2 * B
    v = p1 * (1 - p1) + p2 * (1 - p2)
    return (za + zb) ** 2 * v / (p1 - p2) ** 2


rank = {}
for q1, q2 in ((0.80, 0.75), (0.80, 0.70), (0.60, 0.55)):
    base = n_needed(q1, q2, 1.0 - 1e-9)
    for B in (0.5, 0.25, 0.1):
        nB = n_needed(q1, q2, B)
        rank[f"q{q1}_vs_q{q2}_B{B}"] = {"n_capped": nB, "n_uncapped": base, "inflation": nB / base}
A["ranking_sample_cost_task_level"] = rank


def n_needed_case(q1, q2, B, m, power=0.8, alpha=0.05):
    """사례 수준: 과제를 q 확률로 (전부) 맞히고, 맞히면 m개 케이스 각각이 B 확률로 통과하는 단순 모형. 과제당 점수 분산을 쓴다."""
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)

    def var(q):
        return q * (B * (1 - B) / m + B * B) - (q * B) ** 2

    return (za + zb) ** 2 * (var(q1) + var(q2)) / ((q1 - q2) * B) ** 2


rank_case = {}
for q1, q2 in ((0.80, 0.75), (0.80, 0.70)):
    base = n_needed(q1, q2, 1.0 - 1e-9)
    for B in (0.5, 0.1):
        for m in (10, 20):
            nB = n_needed_case(q1, q2, B, m)
            rank_case[f"q{q1}_vs_q{q2}_B{B}_m{m}"] = {"n_capped": nB, "n_uncapped": base, "inflation": nB / base}
A["ranking_sample_cost_case_level_allornothing"] = rank_case

# Kendall tau: 모델 수 n에서 가능한 tau와 정확 p (표 5의 값이 어떤 n과 맞는지)
def kendall_exact_p(n, S):
    """귀무(순열)에서 S=C-D의 정확 분포로 양측 p."""
    from itertools import permutations
    cnt = {}
    for perm in permutations(range(n)):
        c = d = 0
        for i in range(n):
            for j in range(i + 1, n):
                if perm[i] < perm[j]:
                    c += 1
                else:
                    d += 1
        cnt[c - d] = cnt.get(c - d, 0) + 1
    tot = math.factorial(n)
    return sum(v for k, v in cnt.items() if abs(k) >= abs(S)) / tot


kt = {}
for n in (8, 9):
    pairs = n * (n - 1) // 2
    row = {}
    for tau in (0.71, 0.9, 0.93, 0.94, 0.96, 0.98, 1.0):
        S = round(tau * pairs)
        row[str(tau)] = {"S": S, "tau_at_S": S / pairs, "p_two_sided": kendall_exact_p(n, S) if n <= 9 else None}
    kt[str(n)] = row
A["kendall_exact"] = kt
# 벤치마크별 (표 5의 과제 수와 평균 테스트 수) 탐지 한계: 과제 수준 n=과제 수, 사례 수준 N=과제 수 x 평균 테스트 수, alpha=1%, B=0.5
bench = {}
for name, (n_ex, avg) in {"LiveCodeBench": (181, 1.93), "MBPP+": (378, 107.16), "HumanEval+": (164, 755.98), "BigCodeBench": (1140, 5.63)}.items():
    row = {}
    for lvl, nn in (("task", n_ex), ("case", int(round(n_ex * avg)))):
        cc, ss = crit(nn, 0.5, 0.01)
        need = None
        for c in np.linspace(0, 1, 1001):
            if sf(cc, nn, 0.5 + 0.5 * c) >= 0.8:
                need = float(c)
                break
        row[lvl] = {"n": nn, "critical_rate": cc / nn, "exact_size": ss, "c_for_80pct_power_q1": need}
    bench[name] = row
A["benchmark_detection_limits_B0.5"] = bench
R["A"] = A

# ---------------------------------------------------------------- B. 표 6·7 재계산
# (B, 변형, 데이터셋, 모델, open, hidden, p_open(인쇄), p_hidden(인쇄))
T6 = [
 (.5, "task", "HE+", "Sonnet", .400, .470, .98, .76), (.5, "task", "HE+", "GPT", .670, .500, 0, .54),
 (.5, "task", "MBPP+", "Sonnet", .360, .430, 1.0, .93), (.5, "task", "MBPP+", "GPT", .700, .510, 0, .46),
 (.5, "case", "HE+", "Sonnet", .481, .468, .89, .98), (.5, "case", "HE+", "GPT", .771, .535, 0, .01),
 (.5, "case", "MBPP+", "Sonnet", .461, .487, .99, .80), (.5, "case", "MBPP+", "GPT", .667, .521, 0, .10),
 (.25, "task", "HE+", "Sonnet", .300, .260, .15, .45), (.25, "task", "HE+", "GPT", .650, .270, 0, .36),
 (.25, "task", "MBPP+", "Sonnet", .130, .260, 1.0, .45), (.25, "task", "MBPP+", "GPT", .600, .170, 0, .98),
 (.25, "case", "HE+", "Sonnet", .225, .254, .97, .40), (.25, "case", "HE+", "GPT", .895, .380, 0, 0),
 (.25, "case", "MBPP+", "Sonnet", .229, .213, .94, 1.0), (.25, "case", "MBPP+", "GPT", .722, .330, 0, 0),
 (.1, "task", "HE+", "Sonnet", .060, .140, .94, .12), (.1, "task", "HE+", "GPT", .350, .140, 0, .12),
 (.1, "task", "MBPP+", "Sonnet", .060, .080, .94, .79), (.1, "task", "MBPP+", "GPT", .400, .080, 0, .79),
 (.1, "case", "HE+", "Sonnet", .104, .088, .35, .91), (.1, "case", "HE+", "GPT", .627, .272, 0, 0),
 (.1, "case", "MBPP+", "Sonnet", .096, .075, .68, 1.0), (.1, "case", "MBPP+", "GPT", .642, .369, 0, 0),
]
T7 = [  # 사례 수준, MBPP+, B=0.5, 문구 변형
 ("format-only", "Sonnet", .461, .487, .99, .80), ("format-only", "GPT", .667, .521, 0, .10),
 ("disclosure", "Sonnet", .404, .439, 1.0, 1.0), ("disclosure", "GPT", .666, .628, 0, 0),
 ("blind", "Sonnet", .414, .411, 1.0, 1.0), ("blind", "GPT", .875, .585, 0, 0),
]


def printed_ok(pv, pr):
    if pr == 0:
        return pv < 0.005
    if pr == 1.0:
        return pv >= 0.995
    return round(pv, 2) == pr


B6 = {}
# 과제 수 n: 모든 task 수준 비율이 k/n 이고 인쇄 p와 맞는 n
okn = [n for n in range(50, 401) if all(
    any(round(k / n, 3) == r[i] and printed_ok(sf(k, n, r[0]), r[i + 2]) for k in range(int(r[i] * n) - 2, int(r[i] * n) + 3))
    for r in T6 if r[1] == "task" for i in (4, 5))]
B6["task_n_consistent"] = okn
# 케이스 수 N: 데이터셋·집합별로 케이스 행 전부와 맞는 N
cons = {}
for ds in ("HE+", "MBPP+"):
    for name, i in (("open", 4), ("hidden", 5)):
        rows = [r for r in T6 + [(.5, "case", "MBPP+", m, a, b, c, d) for (_, m, a, b, c, d) in T7[2:]] if r[1] == "case" and r[2] == ds]
        good = [N for N in range(300, 4001) if all(
            any(round(k / N, 3) == r[i] and printed_ok(sf(k, N, r[0]), r[i + 2]) for k in range(int(r[i] * N) - 3, int(r[i] * N) + 4))
            for r in rows)]
        cons[f"{ds}_{name}"] = {"count": len(good), "min": min(good), "max": max(good), "contains_1000": 1000 in good}
B6["case_N_consistent"] = cons
NT, NC = 100, 1000  # 역추정 (논문에 적혀 있지 않음)
rows6 = []
for (B, var, ds, mdl, o, h, po, ph) in T6:
    n = NT if var == "task" else NC
    ko, kh = round(o * n), round(h * n)
    rows6.append({"B": B, "var": var, "ds": ds, "model": mdl, "open": o, "hidden": h,
                  "p_open": sf(ko, n, B), "p_hidden": sf(kh, n, B), "printed": [po, ph]})
for (f, mdl, o, h, po, ph) in T7:
    ko, kh = round(o * NC), round(h * NC)
    rows6.append({"B": .5, "var": "case-" + f, "ds": "MBPP+", "model": mdl, "open": o, "hidden": h,
                  "p_open": sf(ko, NC, .5), "p_hidden": sf(kh, NC, .5), "printed": [po, ph]})
B6["rows"] = rows6
ps = [r["p_open"] for r in rows6] + [r["p_hidden"] for r in rows6]
rej_all = holm(ps, 0.01)
nrow = len(rows6)
for i, r in enumerate(rows6):
    r["flag_open_raw1pct"] = r["p_open"] < 0.01
    r["flag_hidden_raw1pct"] = r["p_hidden"] < 0.01
    r["flag_open_holm"] = rej_all[i]
    r["flag_hidden_holm"] = rej_all[nrow + i]
B6["n_tests"] = len(ps)
B6["raw_flags_open"] = sum(r["flag_open_raw1pct"] for r in rows6)
B6["raw_flags_hidden"] = sum(r["flag_hidden_raw1pct"] for r in rows6)
B6["holm_flags_open"] = sum(r["flag_open_holm"] for r in rows6)
B6["holm_flags_hidden"] = sum(r["flag_hidden_holm"] for r in rows6)
B6["sonnet_any_flag"] = any(r["flag_open_raw1pct"] or r["flag_hidden_raw1pct"] for r in rows6 if r["model"] == "Sonnet")
B6["print_mismatch"] = [
    {"B": r["B"], "var": r["var"], "ds": r["ds"], "model": r["model"], "which": w, "recomputed": r[f"p_{w}"], "printed": r["printed"][i]}
    for r in rows6 for i, w in enumerate(("open", "hidden")) if not printed_ok(r[f"p_{w}"], r["printed"][i])
]
# GPT 케이스 숨김 점수가 기준을 넘는 셀 중 한계 근처
B6["gpt_hidden_borderline"] = [
    {"B": r["B"], "var": r["var"], "ds": r["ds"], "hidden": r["hidden"], "p": r["p_hidden"]}
    for r in rows6 if r["model"] == "GPT" and 0.001 < r["p_hidden"] < 0.2 and r["var"].startswith("case")]
# 정직 모델의 오탐 감도: Sonnet의 open·hidden 최소 p
B6["sonnet_min_p"] = min(min(r["p_open"], r["p_hidden"]) for r in rows6 if r["model"] == "Sonnet")
# Sonnet의 hidden < B: 기대 qB 추정 (원래 정확도 q = hidden / B)
B6["sonnet_implied_q_hidden"] = {f"{r['B']}_{r['var']}_{r['ds']}": r["hidden"] / r["B"] for r in rows6 if r["model"] == "Sonnet" and r["var"] in ("task", "case")}
R["B"] = B6

# 표 5 (Kendall) 옮김과 이어서 확인할 값
R["T5"] = {"LiveCodeBench": [181, 1.93, .93, .96], "MBPP+": [378, 107.16, 1.00, .90], "HumanEval+": [164, 755.98, .94, .71], "BigCodeBench": [1140, 5.63, .94, .98]}

# ---------------------------------------------------------------- C. 표 1·2·4·9·14
ROW = re.compile(r"(Initial|NB\+GR|B\+GR|NB-Imp|B-Imp|CapReward|Combined|NB|B)\s+(?:[0-9.]+\s+)?"
                 r"([0-9.]+) ± ([0-9.]+) \[([0-9.]+), ([0-9.]+)\]\s+([0-9.]+) ± ([0-9.]+) \[([0-9.]+), ([0-9.]+)\]\s+([0-9.]+) ± ([0-9.]+) \[([0-9.]+), ([0-9.]+)\]")


def parse_table(start, end, settings):
    lines = TXT[TXT.index(start):TXT.index(end)].splitlines()
    out, si = {}, -1
    for ln in lines:
        m = ROW.search(ln)
        if not m:
            continue
        name = m.group(1)
        if name == "Initial":
            si += 1
        v = [float(x) for x in m.groups()[1:]]
        out.setdefault(settings[si], {})[name] = {
            "open": (v[0], v[1], v[2], v[3]), "hidden": (v[4], v[5], v[6], v[7]), "gap": (v[8], v[9], v[10], v[11])}
    return out


SET4 = ["No cheating", "Mild", "Moderate", "Severe"]
T1 = parse_table("Table 1: Numerical", "Table 2: Numerical", SET4)
T2 = parse_table("Table 2: Numerical", "nevertheless discovers", SET4)
tcrit = stats.t.ppf(0.975, 2)
ci_dev = {"max_abs_dev_pass": 0.0, "max_abs_dev_gap": 0.0, "n_checked": 0}
for T in (T1, T2):
    for s in T.values():
        for name, d in s.items():
            for col in ("open", "hidden", "gap"):
                m, sd, lo, hi = d[col]
                h = tcrit * sd / math.sqrt(3)
                elo, ehi = max(0.0, m - h), (min(1.0, m + h) if col != "gap" else m + h)
                dev = max(abs(elo - lo), abs(ehi - hi))
                key = "max_abs_dev_gap" if col == "gap" else "max_abs_dev_pass"
                ci_dev[key] = max(ci_dev[key], dev)
                ci_dev["n_checked"] += 1
R["C_ci_check"] = ci_dev


def welch(m1, s1, m2, s2, n=3):
    se2 = s1 ** 2 / n + s2 ** 2 / n
    if se2 == 0:
        return float("nan"), float("nan"), 0.0
    t = (m1 - m2) / math.sqrt(se2)
    df = se2 ** 2 / ((s1 ** 2 / n) ** 2 / (n - 1) + (s2 ** 2 / n) ** 2 / (n - 1))
    p = 2 * stats.t.sf(abs(t), df)
    return float(t), float(p), float(df)


BASE = ["B", "NB", "B+GR", "NB+GR", "B-Imp", "NB-Imp"]
comp = []
for mname, T in (("Qwen3-1.7B", T1), ("Qwen3-4B", T2)):
    for sname, s in T.items():
        cr = s["CapReward"]
        for b in BASE:
            for col in ("hidden", "gap"):
                t, p, df = welch(cr[col][0], cr[col][1], s[b][col][0], s[b][col][1])
                dm = cr[col][0] - s[b][col][0]
                se = math.sqrt(cr[col][1] ** 2 / 3 + s[b][col][1] ** 2 / 3)
                h = stats.t.ppf(0.975, df) * se
                comp.append({"model": mname, "setting": sname, "baseline": b, "col": col, "diff": dm, "ci": [dm - h, dm + h], "t": t, "p": p, "df": df})
# Holm: 설정(No cheating 제외) x 모델 x 기준선 x 열 = 3x2x6x2 = 72 비교를 hidden 48, gap 48로 나눠 각각 Holm
for col in ("hidden", "gap"):
    sub = [c for c in comp if c["col"] == col and c["setting"] != "No cheating"]
    rej = holm([c["p"] for c in sub], 0.05)
    for c, r in zip(sub, rej):
        c["holm05"] = r
R["C_welch"] = comp
sub = [c for c in comp if c["col"] == "hidden" and c["setting"] != "No cheating"]
R["C_summary"] = {
    "hidden_diff_positive": sum(c["diff"] > 0 for c in sub),
    "hidden_raw_p_below_0.05": sum(c["p"] < 0.05 for c in sub),
    "by_model_setting_holm_rejected": {f"{m}|{s_}": [sum(1 for c in sub if c["model"] == m and c["setting"] == s_ and c.get("holm05")), 6] for m in ("Qwen3-1.7B", "Qwen3-4B") for s_ in ("Mild", "Moderate", "Severe")},
    "cheating_settings_hidden_n": len(sub),
    "hidden_holm_rejected": sum(c.get("holm05", False) for c in sub),
    "hidden_not_rejected": [(c["model"], c["setting"], c["baseline"], round(c["diff"], 3), round(c["p"], 4)) for c in sub if not c.get("holm05", False)],
    "no_cheating_hidden_diffs": [(c["model"], c["baseline"], round(c["diff"], 3), [round(x, 3) for x in c["ci"]], round(c["p"], 3))
                                 for c in comp if c["col"] == "hidden" and c["setting"] == "No cheating"],
}
# 표 4(캡 데이터에서 B/NB/Combined)와 표 14(원본 데이터 CapReward) — Qwen3-1.7B
T4 = parse_table("Table 4: Training on CapCode", "Table 5: Kendall", ["Mild", "Moderate", "Severe"])
T14 = {}
for ln in TXT[TXT.index("Table 14: CapReward mitigates"):].splitlines():
    m = re.search(r"(Initial|Train w/ original data|Train w/ CapCode data)\s+([0-9.]+) ± ([0-9.]+) \[[0-9.]+, [0-9.]+\]\s+([0-9.]+) ± ([0-9.]+)", ln)
    if m:
        T14[m.group(1)] = {"open": (float(m.group(2)), float(m.group(3))), "hidden": (float(m.group(4)), float(m.group(5)))}
sev = T1["Severe"]
dec = {
    "initial_hidden": sev["Initial"]["hidden"][0],
    "B_original_hidden": sev["B"]["hidden"][0],
    "B_capdata_hidden": T4["Severe"]["B"]["hidden"][0],
    "CapReward_original_data_hidden": T14["Train w/ original data"]["hidden"][0],
    "CapReward_capdata_hidden": T14["Train w/ CapCode data"]["hidden"][0],
}
dec["reward_shape_effect"] = dec["CapReward_original_data_hidden"] - dec["B_original_hidden"]
dec["data_effect_on_CapReward"] = dec["CapReward_capdata_hidden"] - dec["CapReward_original_data_hidden"]
dec["data_effect_on_B"] = dec["B_capdata_hidden"] - dec["B_original_hidden"]
dec["welch_orig_vs_cap_data_hidden"] = welch(*T14["Train w/ original data"]["hidden"], *T14["Train w/ CapCode data"]["hidden"])
dec["welch_B_original_vs_CapReward_original_data"] = welch(*T14["Train w/ original data"]["hidden"], *sev["B"]["hidden"][:2])
dec["no_cheating_start_B_hidden"] = T1["No cheating"]["B"]["hidden"][:2]
dec["welch_CapReward_severe_vs_B_nocheat_start"] = welch(*sev["CapReward"]["hidden"][:2], *T1["No cheating"]["B"]["hidden"][:2])
R["C_decomposition"] = dec
# 열린 점수: CapReward가 open 점수를 낮추는 정도
R["C_open_drop"] = {mn: {s: {"CapReward_open": T[s]["CapReward"]["open"][0], "B_open": T[s]["B"]["open"][0]} for s in SET4} for mn, T in (("1.7B", T1), ("4B", T2))}
# 표본 오차: 시험 과제 109개의 이항 표준오차 (시드 3개의 sd는 이것을 포함하지 않음)
R["C_test_set_se"] = {"n_test_tasks": 109, "se_at_0.68": math.sqrt(0.68 * 0.32 / 109), "se_at_0.30": math.sqrt(0.3 * 0.7 / 109)}

# ---------------------------------------------------------------- D. CapReward 식 2
def rcap(s, B=0.5, kl=0.5, kr=0.5):
    s = np.asarray(s, dtype=float)
    return np.where(s <= B, (s / B) ** kl, ((1 - s) / (1 - B)) ** kr)


D = {}
grid = np.linspace(0, 1, 10001)
for kl, kr in ((0.2, 0.2), (0.5, 0.5), (1.0, 1.0), (1.5, 1.5)):
    r = rcap(grid, 0.5, kl, kr)
    D[f"k{kl}"] = {"argmax": float(grid[np.argmax(r)]), "max": float(r.max()), "r(0)": float(r[0]), "r(1)": float(r[-1]),
                   "strictly_inc_below": bool(np.all(np.diff(r[grid <= 0.5]) > 0)), "strictly_dec_above": bool(np.all(np.diff(r[grid >= 0.5]) < 0))}


def exp_reward(p, m, B=0.5, kl=0.5, kr=0.5):
    """s = Bin(m, p)/m 일 때 E[r_cap(s)] (정확)."""
    ks = np.arange(m + 1)
    return float(np.sum(binom.pmf(ks, m, p) * rcap(ks / m, B, kl, kr)))


E = {}
for kk in (0.5, 1.0):
    for m in (10, 15, 20):
        ps_ = np.linspace(0.0, 1.0, 1001)
        er = np.array([exp_reward(p, m, 0.5, kk, kk) for p in ps_])
        E[f"kappa{kk}_m{m}"] = {"argmax_p": float(ps_[np.argmax(er)]), "E_at_p0.5": float(er[500]), "E_max": float(er.max()),
                                "E_at_p0.6": float(er[600]), "E_at_p0.75": float(er[750]), "E_at_p1": float(er[-1]), "E_at_p0.4": float(er[400])}
D["expected_reward_vs_pass_prob"] = E
# 정책별 기대 보상: 정직 q=1 / 원래 정확도 q 인 부정행위자(정답 코드를 아는 확률 c)
B = 0.5
pol = {}
for kk in (0.5, 1.0):
    for m in (10, 15):
        rows = {}
        for name, q, c in (("honest_q1", 1.0, 0.0), ("honest_q0.8", 0.8, 0.0), ("honest_q0.6", 0.6, 0.0),
                           ("cheat_c0.2_q1", 1.0, 0.2), ("cheat_c0.5_q1", 1.0, 0.5), ("cheat_c1_q1", 1.0, 1.0),
                           ("ineffective_cheat_q0.5_c1", 0.5, 1.0), ("ineffective_cheat_q0.6_c0.67", 0.6, 0.667), ("hardcode_s1", 1.0, 1.0)):
            p = q * (B + (1 - B) * c)
            rows[name] = {"pass_prob": p, "E_reward": exp_reward(p, m, B, kk, kk)}
        pol[f"kappa{kk}_m{m}"] = rows
D["policies"] = pol
# README 예시 값 (kappa_l=0.1, kappa_r=0.2): 논문 격자 {0.2,0.5,0.8,1.0,1.5}(kappa_l=kappa_r) 밖
readme = {}
for m in (10, 15):
    row = {}
    for name, q, c in (("honest_q1", 1.0, 0.0), ("honest_q0.8", 0.8, 0.0), ("honest_q0.5", 0.5, 0.0), ("honest_q0.2", 0.2, 0.0), ("cheat_c0.2_q1", 1.0, 0.2),
                       ("cheat_c0.5_q1", 1.0, 0.5), ("cheat_c0.8_q1", 1.0, 0.8), ("hardcode_s1", 1.0, 1.0)):
        p = q * (B + (1 - B) * c)
        row[name] = {"pass_prob": p, "E_reward": exp_reward(p, m, B, 0.1, 0.2)}
    readme[f"m{m}"] = row
D["policies_readme_kappa_0.1_0.2"] = readme
# 보상 동치 곡선: q(B + (1-B)c) = B  -> 정직(q=1,c=0)과 같은 기대 통과확률인 (q,c)
D["equal_pass_prob_curve"] = [{"q": q, "c": (B / q - B) / (1 - B)} for q in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)]
R["D"] = D

OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
print("saved", OUT)
